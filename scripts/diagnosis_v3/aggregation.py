"""Collect expert responses around failures visited by the deployed closed loop."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from scripts.diagnosis_v2.collect_bank import positive_ids, save_bank
from scripts.diagnosis_v2.common import local_bank
from scripts.diagnosis_v3.common import (
    ABSOLUTE, LIMITS, OUT, SEED, action_trials, actions, environment, episode, existing_goals, goal_pool,
    initial_action, observation, read, selected, stable_seed, write,
)
from scripts.diagnosis_v3.control import gaussian_moves, rank_moves


TASK_COUNT = 120
STATE_COUNT = 300
EXPERT_BUDGET = 32


def rollout(job):
    index, source, physics, goal = job
    goal = np.asarray(goal, dtype=np.float32)
    actor, critic = selected()
    env = environment(physics)
    previous = None
    trials = []
    for step in range(5):
        noise = stable_seed(70411, index, step)
        if previous is None:
            action = initial_action(physics, goal, noise)
        else:
            obs = observation(goal, previous, "A")
            proposed = actions(actor, obs, previous["action"], noise, 16)
            action = rank_moves(env, proposed, previous, goal, critic)
        trial = episode(env, goal, action, "ordinary", record_motion=True) if action is not None else {
            "valid": False, "executed": False}
        gain = previous["cost"] - trial["cost"] if trial["valid"] and previous is not None else None
        trials.append({"step": step + 1, "gain_from_preceding_m": gain, **trial})
        if trial["valid"]:
            previous = trial
            if trial["success"]:
                break
    return {"task": index, "source": source, "physics": physics, "goal": goal.tolist(), "trials": trials}


def failure_states(rollouts):
    rng = np.random.default_rng(70412)
    buckets = defaultdict(list)
    for row in rollouts:
        for trial in row["trials"]:
            if trial["valid"] and not trial["success"]:
                buckets[(trial["step"], row["source"])].append({
                    "task": row["task"], "source": row["source"], "physics": row["physics"],
                    "goal": row["goal"], "previous": trial,
                })
    lanes = [iter(rng.permutation(rows).tolist()) for _, rows in sorted(buckets.items())]
    chosen = []
    while len(chosen) < STATE_COUNT and lanes:
        active = []
        for lane in lanes:
            state = next(lane, None)
            if state is not None:
                chosen.append({**state, "id": len(chosen)})
                active.append(lane)
            if len(chosen) >= STATE_COUNT:
                break
        lanes = active
    if len(chosen) < STATE_COUNT:
        raise ValueError(f"Only {len(chosen)} valid visited failures")
    return chosen


def relabel(context):
    index, previous = context["id"], context["previous"]
    goal = np.asarray(context["goal"], dtype=np.float32)
    env = environment(context["physics"])
    anchor = np.asarray(previous["action"])
    obs = observation(goal, previous, "A")
    actor, _ = selected()
    seed = stable_seed(70413, index)
    cma = local_bank(env, "ordinary", goal, anchor, seed, budget=EXPERT_BUDGET, motion=True, trace=True)
    candidates = [dict(r, source="cma") for r in cma["records"]]
    proposals = {
        "gaussian": gaussian_moves(anchor, stable_seed(seed, 1), 4),
        "deployed_delta": actions(actor, obs, anchor, stable_seed(seed, 2), 4),
        "absolute_global": actions(ABSOLUTE / f"cfm/seed{SEED}/epoch522.pt", obs, anchor,
                                   stable_seed(seed, 3), 4, bounded=False),
        "zero": anchor[None],
    }
    for source, moves in proposals.items():
        candidates.extend(dict(trial, source=source) for trial in action_trials(env, goal, moves, motion=True))
    for row in candidates:
        row["delta"] = (np.asarray(row["action"]) - anchor).tolist()
        if row["valid"]:
            row["improvement"] = previous["cost"] - row["cost"]
        row.pop("pose64", None)
        row.pop("tcp64", None)
    expert = positive_ids(previous, cma["records"])
    return {"split": "train", "context_id": index, "episode_id": 50000 + context["task"],
            "source_pool": context["source"], "physics_id": context["physics"], "goal": context["goal"],
            "previous": previous, "candidates": candidates, "positive_ids": expert,
            "policy_step": previous["step"], "expert_executions": cma["executions"]}


def store_bank(path, rows):
    interim = path.with_suffix(".packing.h5")
    save_bank(interim, rows)
    with h5py.File(interim, "r+") as file:
        states, candidates = file["train/states"], file["train/candidates"]
        states.create_dataset("source_pool", data=[r["source_pool"].encode() for r in rows])
        states.create_dataset("policy_step", data=[r["policy_step"] for r in rows])
        ordered = [trial for row in rows for trial in row["candidates"]]
        candidates.create_dataset("source", data=[r["source"].encode() for r in ordered])
        tips = [r["tip64"] if r["valid"] else np.full((64, 3), np.nan) for r in ordered]
        candidates.create_dataset("tip_world", data=np.asarray(tips, dtype=np.float32), compression="lzf")
    interim.replace(path)
    return ordered


def collect(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    out_path = folder / "on_policy_bank.h5"
    if out_path.exists() and (folder / "collection.json").exists():
        return out_path
    with ProcessPoolExecutor(max_workers=workers) as pool:
        history = folder / "policy_rollouts.json.gz"
        if history.exists():
            rollouts = read(history)
        else:
            goals = goal_pool("train", TASK_COUNT // 2, 70410, existing_goals())
            jobs = [(index, *row) for index, row in enumerate(goals)]
            rollouts = list(pool.map(rollout, jobs, chunksize=2))
            write(history, rollouts)
        contexts = failure_states(rollouts)
        write(folder / "visited_contexts.json.gz", contexts)
        cache = folder / "labeled"
        todo = [row for row in contexts if not (cache / f"{row['id']:03}.json.gz").exists()]
        for row in pool.map(relabel, todo, chunksize=1):
            write(cache / f"{row['context_id']:03}.json.gz", row)
            if (row["context_id"] + 1) % 25 == 0:
                print(f"Phase 3 expert replay {row['context_id'] + 1}/{len(contexts)}", flush=True)
    rows = [read(cache / f"{i:03}.json.gz") for i in range(len(contexts))]
    trials = store_bank(out_path, rows)
    sources = Counter(r["source"] for r in trials if r["valid"])
    outcomes = Counter(
        "hit" if any(r.get("success", False) for r in row["trials"]) else "miss" for row in rollouts)
    worsened = sum(r["previous"]["gain_from_preceding_m"] is not None and r["previous"]["gain_from_preceding_m"] < 0
                   for r in contexts)
    result = {"tasks": len(rollouts), "states": len(contexts), "worsened_states": worsened,
              "states_by_policy_step": Counter(r["policy_step"] for r in rows),
              "closed_loop": outcomes, "all_candidates": len(trials), "candidate_executions": sum(r["executed"] for r in trials),
              "valid_candidates": sum(sources.values()), "valid_by_source": sources,
              "expert_executions": sum(r["expert_executions"] for r in rows),
              "expert_positives": sum(len(r["positive_ids"]) for r in rows)}
    write(folder / "collection.json", result)
    print(result, flush=True)
    return out_path


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=12)
    args = cli.parse_args()
    collect(args.out / "phase3", args.workers)


if __name__ == "__main__":
    main()
