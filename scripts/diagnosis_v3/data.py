"""Preserve the original actor labels and attach measured outcome metadata."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from scripts.chain_experiment.task import THRESHOLD
from scripts.diagnosis_v2.common import FEATURES, TASKS, V1
from scripts.diagnosis_v2.features import state_arrays, transform
from scripts.diagnosis_v3.common import LIMITS, MIXED, OUT, SUCCESS, goal_key, read, write


MODES = ("positive", "nonnegative", "all")


def edge_key(physics, goal, previous, successor):
    name = physics.decode() if isinstance(physics, bytes) else physics
    endpoints = [tuple(np.round(np.asarray(action, dtype=float), 5)) for action in (previous, successor)]
    return name, goal_key(goal), *endpoints


def edge_metadata():
    successful, unsuccessful = {}, set()
    with h5py.File(SUCCESS / "labels.h5") as file:
        for split in ("train", "val"):
            rows = file[f"{split}/mixed"]
            columns = (rows[key][:] for key in ("physics_id", "goal", "previous", "next_action", "chain_length", "step"))
            for name, goal, prev, nxt, length, step in zip(*columns, strict=True):
                key = edge_key(name, goal, prev, nxt)
                successful[key] = min(int(length - step), successful.get(key, int(length)))
    for source in TASKS:
        for row in read(V1 / f"{source}_episodes.json.gz"):
            chain = row["chain"]
            if row["start"] != "miss" or any(r["geometric_error_m"] <= THRESHOLD for r in chain):
                continue
            for prev, nxt in zip(chain, chain[1:]):
                unsuccessful.add(edge_key(row["physics"], row["goal"], prev["action"], nxt["action"]))
    return successful, unsuccessful


def examples(fold, mode, successful, unsuccessful, *, local_only=False):
    states, candidates = fold["states"], fold["candidates"]
    valid, positive, hit, gain = (candidates[key][:] for key in ("valid", "positive", "success", "improvement"))
    eligible = {"positive": positive, "nonnegative": gain >= 0, "all": valid}[mode]
    raw_delta = candidates["candidate_delta"][:]
    mask = valid & eligible
    if local_only:
        mask &= (np.abs(raw_delta) <= LIMITS + 1e-8).all(axis=1)
    ids = candidates["context_id"][:][mask]
    obs = transform(state_arrays(states), "A")
    labels = {key: obs[key][ids].astype(np.float32) for key in FEATURES}
    labels["action"] = raw_delta[mask].astype(np.float32)
    labels["next_action"] = candidates["candidate_action"][:][mask].astype(np.float32)
    previous_cost = states["previous_cost"][:][ids]
    next_cost = candidates["candidate_cost"][:][mask]
    improvement = previous_cost - next_cost
    np.testing.assert_allclose(improvement, gain[mask], rtol=0, atol=1e-8)
    eventual = np.full(len(ids), -1, dtype=np.int8)
    remaining = np.full(len(ids), -1, dtype=np.int16)
    member = np.zeros(len(ids), dtype=bool)
    physics = states["physics_id"][:][ids]
    fixed = zip(physics, labels["goal"], labels["previous"], labels["next_action"], hit[mask], strict=True)
    for index, (name, goal, previous, successor, achieved) in enumerate(fixed):
        key = edge_key(name, goal, previous, successor)
        distance = successful.get(key)
        if distance is not None:
            member[index] = True
            eventual[index], remaining[index] = 1, distance
        elif achieved:
            eventual[index], remaining[index] = 1, 1
        elif key in unsuccessful:
            eventual[index] = 0
    return {**labels, "previous_cost": previous_cost, "next_cost": next_cost, "improvement": improvement,
            "quality": (improvement / np.maximum(previous_cost, 1e-6)).astype(np.float32)[:, None],
            "eventual_success": eventual, "remaining_steps": remaining, "next_success": hit[mask],
            "in_success_chain": member, "context_id": ids}


def pack(folder, *, extra=None):
    folder.mkdir(parents=True, exist_ok=True)
    successful, unsuccessful = edge_metadata()
    summary = {}
    for mode in MODES:
        path = folder / f"{mode}_labels.h5"
        tmp = path.with_suffix(".partial.h5")
        totals = summary[mode] = {}
        with (h5py.File(tmp, "w") as target,
              h5py.File(MIXED / "expanded_bank.h5") as train,
              h5py.File(MIXED / "pooled_bank.h5") as val,
              h5py.File(MIXED / "expanded_labels.h5") as original):
            for split, file in (("train", train), ("val", val)):
                rows = examples(file[split], mode, successful, unsuccessful)
                if mode == "positive":
                    for key in (*FEATURES, "action"):
                        np.testing.assert_array_equal(rows[key], original[f"{split}/mixed/{key}"][:])
                root = target.create_group(f"{split}/original")
                for key, values in rows.items():
                    root.create_dataset(key, data=values, compression="lzf")
                totals[split] = {"original": len(rows["action"]),
                                 "original_known_success_chain": int(rows["in_success_chain"].sum()),
                                 "original_unknown_eventual": int(np.sum(rows["eventual_success"] < 0)),
                                 "original_hits": int(rows["next_success"].sum())}
                if extra is not None and split == "train":
                    with h5py.File(extra) as added:
                        rows = examples(added[split], mode, successful, unsuccessful, local_only=True)
                    root = target.create_group(f"{split}/aggregated")
                    for key, values in rows.items():
                        root.create_dataset(key, data=np.concatenate([values, values]), compression="lzf")
                    totals[split].update(new_rows=len(rows["action"]), new_exposure=2)
        tmp.replace(path)
    write(folder / "labels.json", summary)
    print(summary, flush=True)
    return summary


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    pack(args.out / "phase2")


if __name__ == "__main__":
    main()
