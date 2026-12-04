"""Phase 2: recover archived CMA candidates and collect their full responses."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, OUT, TASKS, V1, environment, local_bank, read, write


COUNTS = {"train": 232, "val": 60}
BUDGET = 32
POSITIVE_CAP = 8
DEDUP_DISTANCE = .30


def select_contexts(task, split, count, rng):
    rows = read(V1 / f"{task}_episodes.json.gz")
    sources = []
    for episode_id, row in enumerate(rows):
        if row["split"] != split or row["start"] != "miss":
            continue
        stages = {}
        for trial in row["inspected"]:
            stages.setdefault(trial["stage"], []).append(trial)
        if stages:
            sources.append((episode_id, row, stages))
    sources = [sources[i] for i in rng.permutation(len(sources))]
    selected = []
    for step in range(max(len(row["chain"]) for _, row, _ in sources)):
        for episode_id, row, stages in sources:
            if step not in stages or step >= len(row["chain"]):
                continue
            goal = np.array(row["goal"])
            assert region_mask(goal[None], split, config("dataset")).item()
            selected.append((task, split, len(selected), episode_id, step, row["physics"], goal,
                             row["chain"][step], stages[step], int(rng.integers(2**30))))
            if len(selected) == count:
                return selected
    raise ValueError(f"only {len(selected)} contexts available for {task}/{split}")


def positive_ids(parent, records):
    ids = [i for i, row in enumerate(records) if row["valid"]
           and (row["success"] or parent["cost"] - row["cost"] >= 0.001)]
    ids.sort(key=lambda i: (not records[i]["success"], records[i]["cost"]))
    selected = []
    for i in ids:
        a = np.asarray(records[i]["action"])
        if all(np.linalg.norm((a - records[j]["action"]) / LIMITS) >= DEDUP_DISTANCE for j in selected):
            selected.append(i)
        if len(selected) == POSITIVE_CAP:
            break
    return selected


def collect(job):
    task, split, index, episode_id, step, physics, goal, prior, candidates, seed = job
    env = environment(physics)
    parent = episode(env, goal, prior["action"], task, record_motion=True)
    assert parent["valid"] and not parent["success"]
    np.testing.assert_allclose(parent["cost"], prior["cost"], atol=1e-10)
    records = []
    calls = 0
    for old in candidates:
        if old["executed"]:
            trial = episode(env, goal, old["action"], task, record_motion=True)
            assert trial["executed"] == old["executed"] and trial["valid"] == old["valid"]
            if trial["valid"]:
                np.testing.assert_allclose(trial["cost"], old["cost"], atol=1e-10)
        else:
            trial = dict(old)
        calls += trial["executed"]
        records.append(dict(trial, action=old["action"], source="archive"))
    replayed = calls
    if calls < BUDGET:
        extra = local_bank(env, task, goal, parent["action"], seed, budget=BUDGET - calls, motion=True, trace=True)
        records.extend(dict(r, source="new_search") for r in extra["records"])
        calls += extra["executions"]
    center = np.array(parent["action"])
    for row in records:
        row["delta"] = (np.array(row["action"]) - center).tolist()
        row["improvement"] = float(parent["cost"] - row["cost"]) if row["valid"] else None
        assert np.max(np.abs(row["delta"]) - LIMITS) <= 1e-8
    return {"split": split, "context_id": index, "episode_id": episode_id, "step": step, "physics_id": physics,
            "goal": goal.tolist(), "previous": parent, "candidates": records, "positive_ids": positive_ids(parent, records),
            "executions": calls, "replayed_executions": replayed}


def save_bank(path, contexts):
    staged = path.with_suffix(".partial.h5")
    with h5py.File(staged, "w") as file:
        for split in COUNTS:
            rows = [row for row in contexts if row["split"] == split]
            group = file.create_group(split)
            states, candidates = group.create_group("states"), group.create_group("candidates")
            parents = [row["previous"] for row in rows]
            columns = {
                "context_id": [row["context_id"] for row in rows], "episode_id": [row["episode_id"] for row in rows],
                "physics_id": [row["physics_id"].encode() for row in rows], "goal": [row["goal"] for row in rows],
                "previous_action": [p["action"] for p in parents], "previous_trajectory": [p["trajectory"] for p in parents],
                "previous_error": [p["error_vector"] for p in parents], "previous_cost": [p["cost"] for p in parents],
                "tip64": [p["tip64"] for p in parents], "tcp64": [p["tcp64"] for p in parents],
                "pose64": [p["pose64"] for p in parents],
                "far_metrics": [[p[key] for key in ("horizontal_m", "chord_m", "speed_m_s")] for p in parents]
            }
            for name, value in columns.items():
                states.create_dataset(name, data=value, compression="lzf")
            extended = []
            missing = np.full((64, 3), np.nan)
            for row in rows:
                for i, trial in enumerate(row["candidates"]):
                    valid = trial["valid"]
                    extended.append((row["context_id"], trial["delta"], trial["action"],
                                     trial["trajectory"] if valid else missing,
                                     trial["cost"] if valid else np.nan,
                                     trial["improvement"] if valid else np.nan,
                                     trial.get("success", False), valid, trial["executed"], i in row["positive_ids"]))
            fields = ("context_id", "candidate_delta", "candidate_action", "candidate_trajectory",
                      "candidate_cost", "improvement", "success", "valid", "executed", "positive")
            for name, value in zip(fields, zip(*extended)):
                candidates.create_dataset(name, data=value, compression="lzf")
    staged.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = OUT / "phase2"
    path = root / f"{args.task}_bank.json.gz"
    if path.is_file():
        rows = read(path)
    else:
        rng = np.random.default_rng(7119)
        jobs = [job for split, count in COUNTS.items() for job in select_contexts(args.task, split, count, rng)]
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(collect, jobs, chunksize=3):
                rows.append(row)
                if len(rows) % 30 == 0:
                    print(f"Phase 2 {args.task}: {len(rows)}/{len(jobs)} contexts", flush=True)
        write(path, rows)
    save_bank(root / f"{args.task}_bank.h5", rows)
    audit = {}
    for split in COUNTS:
        counts = Counter()
        for row in rows:
            if row["split"] != split:
                continue
            counts.update(contexts=1, candidates=len(row["candidates"]), executions=row["executions"],
                          replayed_executions=row["replayed_executions"], positives=len(row["positive_ids"]),
                          contexts_with_multiple=len(row["positive_ids"]) >= 2,
                          valid=sum(r["valid"] for r in row["candidates"]))
        audit[split] = dict(counts)
    write(root / f"{args.task}_audit.json", audit)
    print(args.task, audit, flush=True)


if __name__ == "__main__":
    main()
