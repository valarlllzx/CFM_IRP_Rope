"""Pack complete, physically verified failure-to-hit demonstrations for CFM."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from scripts.chain_experiment.task import THRESHOLD, episode
from scripts.diagnosis_v2.common import LIMITS, V1, environment, read, write
from scripts.diagnosis_v2.features import observation
from scripts.mixed_refinement.common import OUT as MIXED, SOURCE_POOLS


OUT = Path("runs/mixed_success_chains")


def successful_prefix(attempts, *, cost_key):
    """Return the chronological path through the first hit, starting in failure."""
    if not attempts or not attempts[0]["valid"] or attempts[0][cost_key] <= THRESHOLD:
        return []
    for index, trial in enumerate(attempts[1:], start=1):
        if not trial["valid"]:
            return []
        if trial[cost_key] <= THRESHOLD:
            return attempts[:index + 1]
    return []


def archived():
    for source in SOURCE_POOLS:
        for index, row in enumerate(read(V1 / f"{source}_episodes.json.gz")):
            if row["start"] != "miss":
                continue
            path = successful_prefix(row["chain"], cost_key="geometric_error_m")
            if path:
                yield (row["split"], source, f"archive/{source}/{index}", row["physics"], row["goal"],
                       [state["action"] for state in path], [state["geometric_error_m"] for state in path])


def direct(fresh):
    """Each retained action is an actual bounded correction from its own initial miss."""
    with h5py.File(fresh) as bank:
        for split, fold in bank.items():
            states, trials = fold["states"], fold["candidates"]
            ids, valid, hits, costs, actions = (trials[key][:] for key in
                                                ("context_id", "valid", "success", "candidate_cost", "candidate_action"))
            for context in np.unique(ids[valid & hits]):
                candidates = np.flatnonzero(valid & hits & (ids == context))
                best = candidates[costs[candidates].argmin()]
                origin = int(states["episode_id"][context])
                yield (split, states["source_pool"][context].decode(), f"fresh/{origin}",
                       states["physics_id"][context].decode(), states["goal"][context],
                       [states["previous_action"][context], actions[best]],
                       [states["previous_cost"][context], costs[best]])


def verify(job):
    split, source, chain_id, physics, goal, actions, costs = job
    deltas = np.diff(actions, axis=0)
    if deltas.shape != (len(actions) - 1, len(LIMITS)) or (abs(deltas) > LIMITS + 1e-8).any():
        raise ValueError(f"Nonlocal or malformed transition in {chain_id}")
    env = environment(physics)
    path = [episode(env, np.asarray(goal), action, "ordinary", record_motion=True) for action in actions]
    if len(successful_prefix(path, cost_key="cost")) != len(path):
        raise ValueError(f"Invalid failure-to-hit replay in {chain_id}")
    np.testing.assert_allclose([r["cost"] for r in path], costs, rtol=0, atol=1e-8, err_msg=chain_id)
    rows = []
    for step, (previous, successor, delta) in enumerate(zip(path, path[1:], deltas)):
        rows.append({
            **observation(goal, previous, "A"), "action": delta, "next_action": successor["action"],
            "step": step, "chain_length": len(deltas), "chain_id": chain_id.encode(),
            "source_pool": source.encode(), "physics_id": physics.encode(),
            "previous_cost_m": previous["cost"], "next_cost_m": successor["cost"],
            "next_hit": successor["success"],
        })
    return split, rows


def pack(out, by_split):
    path = out / "labels.h5"
    partial = path.with_suffix(".partial.h5")
    summary = {}
    with h5py.File(partial, "w") as file:
        file.attrs.update(active_joints=5, action_dim=len(LIMITS), hit_threshold_m=THRESHOLD,
                          selection="complete_failure_to_first_hit", action_representation="delta_from_previous")
        for split in ("train", "val"):
            chains = by_split[split]
            rows = [row for chain in chains for row in chain]
            if not rows:
                raise ValueError(f"No complete successful {split} paths")
            group = file.create_group(f"{split}/mixed")
            for key in rows[0]:
                values = np.asarray([row[key] for row in rows])
                if values.dtype.kind == "f" and key not in ("previous_cost_m", "next_cost_m"):
                    values = values.astype(np.float32)
                group.create_dataset(key, data=values, compression="lzf")
            summary[split] = {
                "chains": len(chains), "steps": len(rows),
                "intermediate_misses": sum(not row["next_hit"] for row in rows),
                "lengths": Counter(len(chain) for chain in chains),
                "sources": Counter(chain[0]["source_pool"].decode() for chain in chains),
                "origins": Counter(chain[0]["chain_id"].decode().split("/")[0] for chain in chains),
            }
    partial.replace(path)
    write(out / "data.json", summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [*archived(), *direct(MIXED / "fresh_bank.h5")]
    print(f"Replaying {len(jobs)} complete candidate paths", flush=True)
    by_split = defaultdict(list)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, rows in pool.map(verify, jobs, chunksize=4):
            by_split[split].append(rows)
    train_ids = {chain[0]["chain_id"] for chain in by_split["train"]}
    val_ids = {chain[0]["chain_id"] for chain in by_split["val"]}
    if train_ids & val_ids:
        raise ValueError("A chain appears in both splits")
    pack(args.out, by_split)


if __name__ == "__main__":
    main()
