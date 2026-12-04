"""Pool existing physical responses and add newly sampled, shared-policy contexts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.task import THRESHOLD, episode
from scripts.diagnosis_v2.collect_bank import positive_ids, save_bank
from scripts.diagnosis_v2.common import OUT as V2_OUT
from scripts.diagnosis_v2.common import environment, local_bank, model, read, write
from scripts.mixed_refinement.common import FRESH_STARTS, JOINT_OUT, OUT, SOURCE_POOLS


SEED = 30119
CANDIDATE_BUDGET = 32


def parent_replay(job):
    physics, goal, action = job
    result = episode(environment(physics), np.asarray(goal), action, "ordinary", record_motion=True)
    return result


def mixed_candidate(row, base_cost):
    output = {key: row[key] for key in ("action", "delta", "valid", "executed")}
    if row["valid"]:
        value = row["geometric_error_m"]
        output.update(cost=value, improvement=base_cost - value, success=value <= THRESHOLD,
                      trajectory=row["trajectory"])
    return output


def relabel(pool, out):
    contexts = []
    selected = {split: 0 for split in FRESH_STARTS}
    origins = Counter()
    for i, source in enumerate(SOURCE_POOLS):
        rows = read(V2_OUT / f"phase2/{source}_bank.json.gz")
        jobs = [(row["physics_id"], row["goal"], row["previous"]["action"]) for row in rows]
        for row, parent in zip(rows, pool.map(parent_replay, jobs, chunksize=4)):
            if not parent["valid"] or parent["success"]:
                origins[f"{source}_{row['split']}_removed"] += 1
                continue
            np.testing.assert_allclose(parent["geometric_error_m"], row["previous"]["geometric_error_m"], atol=1e-10)
            candidates = [mixed_candidate(c, parent["cost"]) for c in row["candidates"]]
            split = row["split"]
            contexts.append({"split": split, "context_id": selected[split],
                             "episode_id": 10000 * i + row["episode_id"], "physics_id": row["physics_id"],
                             "source_pool": source, "goal": row["goal"], "previous": parent,
                             "candidates": candidates, "positive_ids": positive_ids(parent, candidates)})
            selected[split] += 1
        del rows
        print(f"pooled {source} archive relabeled", flush=True)
    save(out / "pooled_bank.h5", contexts, origins)


def sampled_starts(split, name, rng):
    limit = FRESH_STARTS[split]
    picked, seen = [], set()
    for source in reversed(SOURCE_POOLS):
        with h5py.File(JOINT_OUT / f"{source}_5_labels.h5") as file:
            goals = np.unique(file[split][name]["goal"][:], axis=0)
        quota = limit // 2 if source == "far" else limit
        for goal in rng.permutation(goals):
            if len(picked) >= quota:
                break
            key = goal.tobytes()
            if key not in seen:
                seen.add(key)
                picked.append((source, goal))
    return picked


def acquire(job):
    out, split, name, pool, goal, seed, index = job
    from scripts.solve import choose_action

    env = environment(name)
    initial = model(out / "initial/seed17/checkpoint.pt")
    proposed, _ = choose_action(env, initial, {"goal": goal}, seed, 16, 16)
    if proposed is None:
        return None, f"{split}_rejected"
    parent = episode(env, goal, proposed, "ordinary", record_motion=True)
    if not parent["valid"]:
        return None, f"{split}_numerical"
    if parent["success"]:
        return None, f"{split}_initial_hit"
    searched = local_bank(env, "ordinary", goal, proposed, seed, budget=CANDIDATE_BUDGET, motion=True, trace=True)
    candidates = []
    for trial in searched["records"]:
        trial["delta"] = (np.asarray(trial["action"]) - proposed).tolist()
        if trial["valid"]:
            trial["improvement"] = parent["cost"] - trial["cost"]
        candidates.append(trial)
    return {"split": split, "episode_id": 30000 + index, "physics_id": name, "source_pool": pool,
            "goal": goal.tolist(), "previous": parent, "candidates": candidates,
            "positive_ids": positive_ids(parent, candidates)}, f"{split}_miss"


def grow(pool, out):
    rng = np.random.default_rng(SEED)
    counts = {"train": 0, "val": 0}
    jobs = []
    for split in FRESH_STARTS:
        for name in config("dataset")["train_physics"]:
            for source, goal in sampled_starts(split, name, rng):
                jobs.append((out, split, name, source, goal, int(rng.integers(1, 2**31 - 100)), len(jobs)))
    contexts = []
    outcomes = Counter()
    for i, (row, status) in enumerate(pool.map(acquire, jobs, chunksize=3), start=1):
        outcomes[status] += 1
        if row is not None:
            split = row["split"]
            row["context_id"] = counts[split]
            counts[split] += 1
            contexts.append(row)
        if i % 60 == 0:
            print(f"expanded mixed data: {i}/{len(jobs)} starts processed, {len(contexts)} failure contexts", flush=True)
    save(out / "fresh_bank.h5", contexts, outcomes)


def save(path, rows, outcomes):
    partial = path.with_name(path.stem + "_packing.h5")
    save_bank(partial, rows)
    summary = {"starting_outcomes": outcomes}
    with h5py.File(partial, "r+") as file:
        for split in file:
            labels = [row["source_pool"].encode() for row in rows if row["split"] == split]
            states, candidates = file[split]["states"], file[split]["candidates"]
            states.create_dataset("source_pool", data=labels)
            summary[split] = {"states": len(labels), "sources": Counter(l.decode() for l in labels),
                              "executed": int(candidates["executed"][:].sum()),
                              "valid": int(candidates["valid"][:].sum()),
                              "positive": int(candidates["positive"][:].sum())}
    partial.replace(path)
    write(path.with_suffix(".json"), summary)
    print(path.name, summary, flush=True)


def merge(out):
    path = out / "expanded_bank.h5"
    temporary = path.with_suffix(".partial.h5")
    summary = {}
    with (h5py.File(out / "pooled_bank.h5") as base, h5py.File(out / "fresh_bank.h5") as extra,
          h5py.File(temporary, "w") as final):
        for split in base:
            group = final.create_group(split)
            offset = len(base[f"{split}/states/goal"])
            for side in ("states", "candidates"):
                dest = group.create_group(side)
                for key, data in base[f"{split}/{side}"].items():
                    new = extra[f"{split}/{side}/{key}"][:]
                    if key == "context_id":
                        new = new + offset
                    dest.create_dataset(key, data=np.concatenate([data[:], new]), compression="lzf")
            summary[split] = {"states": len(group["states/goal"]), "base_states": offset,
                              "valid": int(group["candidates/valid"][:].sum()),
                              "positive": int(group["candidates/positive"][:].sum())}
    temporary.replace(path)
    write(path.with_suffix(".json"), summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pooled", "expanded"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.mode == "pooled":
            if not (args.out / "pooled_bank.h5").is_file():
                relabel(pool, args.out)
        elif not (args.out / "fresh_bank.h5").is_file():
            grow(pool, args.out)
    if args.mode == "expanded":
        merge(args.out)


if __name__ == "__main__":
    main()
