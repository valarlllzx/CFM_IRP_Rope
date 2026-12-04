"""Match spatial goal labels and audit the workspace of both joint sets."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import cells, region_mask
from envs.config import config
from scripts.chain_experiment.evaluate import test_goals
from scripts.chain_experiment.prepare import Library
from scripts.chain_experiment.task import OUT as CHAIN_OUT
from scripts.joint_experiment.common import OUT, TASKS, five_file, reference_group, source_for


def paired_labels(first, second, split, rng):
    points = np.array([goal for lib in (first, second) for _, goal in lib.relabel(split, rng)],
                      dtype=np.float32).reshape(-1, 3)
    if not len(points):
        return np.empty((0, 3), np.float32), [[], []]
    points = rng.permutation(points)
    _, indices = np.unique(cells(points, .015), axis=0, return_index=True)
    goals, orders = [], [[], []]
    for goal in points[indices]:
        hits = [lib.neighbors(goal) for lib in (first, second)]
        n = min(len(hits[0]), len(hits[1]), 4)
        if n:
            goals.extend([goal] * n)
            for order, support in zip(orders, hits):
                order.extend(rng.choice(support, n, replace=False))
    return np.asarray(goals, dtype=np.float32).reshape(-1, 3), orders


def workspace_metrics(first, second, goals):
    # Only points in the held-out spatial region contribute to the exploration comparison.
    options = config("dataset")
    points = [lib.goals[region_mask(lib.goals, "test", options)] for lib in (first, second)]
    voxels = [set(map(tuple, cells(p, .05))) for p in points]
    support = [[len(lib.neighbors(goal)) for goal in goals] for lib in (first, second)]
    return {
        "voxel_5cm": [len(v) for v in voxels], "only": [len(a - b) for a, b in (voxels, voxels[::-1])],
        "shared_voxels": len(voxels[0] & voxels[1]), "goals_with_support": [int(np.count_nonzero(x)) for x in support],
        "support": support, "paired_reference_actions": len(first.actions),
        "parents_with_dynamic_frame": [len(np.unique(lib.goal_ids)) for lib in (first, second)],
    }


def shared_far(out):
    """Build a second cohort based on equal reference support, before policy replay."""
    rng = np.random.default_rng(65018)
    with h5py.File(source_for("test")) as raw, h5py.File(five_file(out, "test")) as five:
        group = five["A"]
        libraries = [Library(source, five.attrs["control_dt"], "far")
                     for source in (reference_group(raw["A"], group), group)]
    prior = np.load(out / "far_goals.npy")
    candidates = np.array([g for library in libraries for _, g in library.relabel("test", rng)])
    supported = []
    for goal in rng.permutation(candidates):
        if np.min(np.linalg.norm(prior - goal, axis=1)) < .025:
            continue
        support = [len(library.neighbors(goal)) for library in libraries]
        if min(support) >= 2:
            supported.append((abs(support[0] - support[1]), goal, support))
    chosen, counts = [], []
    for _, goal, support in sorted(supported, key=lambda item: item[0]):
        if any(np.linalg.norm(goal - old) < .05 for old in chosen):
            continue
        chosen.append(goal)
        counts.append(support)
        if len(chosen) == 40:
            break
    if not chosen:
        raise ValueError("no jointly supported far goals")
    np.save(out / "far_shared_goals.npy", chosen)
    (out / "far_shared_support.json").write_text(json.dumps(counts), encoding="utf-8")
    print(f"far shared cohort: {len(chosen)} goals", flush=True)


def run(out):
    rng = np.random.default_rng(65016)
    stats = {"labels": {}, "workspace": {}, "raw": {}}
    for task in TASKS:
        stats["labels"][task] = {}
        with ExitStack() as stack:
            paths = [out / f"{task}_{j}_labels.h5" for j in (3, 5)]
            temp = [p.with_suffix(".partial.h5") for p in paths]
            destinations = [stack.enter_context(h5py.File(path, "w")) for path in temp]
            for split in ("train", "val", "test"):
                if split != "test":
                    stats["labels"][task][split] = {}
                with h5py.File(source_for(split)) as raw, h5py.File(five_file(out, split)) as five:
                    period = five.attrs["control_dt"]
                    for name, group in five.items():
                        three = reference_group(raw[name], group)
                        libraries = [Library(data, period, task) for data in (three, group)]
                        if task == "ordinary":
                            paired = raw[name]
                            parent_ids = group["source_id"][:]
                            stats["raw"].setdefault(split, {})[name] = {
                                "parents": len(group["action"]),
                                "numeric_rejections": int(group.attrs["numerical_rejections"]),
                                "kinematic_rejections": int(group.attrs["constraint_rejections"]),
                                "omitted_parents": int(group.attrs["omitted_parents"]),
                                "j6_max_deviation_rad": float(group["j6_error"][:].max()),
                                "median_wrist_span_rad": np.median(group["wrist_span"][:], axis=0).tolist(),
                                "median_tracking_error_rad": [float(np.median(paired["tracking_error"][parent_ids])),
                                                              float(np.median(group["tracking_error"][:]))],
                                "collision_count": [paired["collision"][parent_ids].sum(axis=0).tolist(),
                                                    group["collision"][:].sum(axis=0).tolist()],
                            }
                        if split == "test":
                            goals = test_goals(task, CHAIN_OUT)
                            stats["workspace"][task] = workspace_metrics(*libraries, goals)
                            np.save(out / f"{task}_goals.npy", goals)
                            continue
                        goals, picks = paired_labels(*libraries, split, rng)
                        stats["labels"][task][split][name] = len(goals)
                        for file, library, ids, joints in zip(destinations, libraries, picks, (3, 5)):
                            subgroup = file.require_group(split).create_group(name)
                            file.attrs["active_joints"] = joints
                            subgroup.create_dataset("goal", data=goals)
                            subgroup.create_dataset("action", data=library.actions[np.asarray(ids, dtype=int)])
                            subgroup.create_dataset("rollout_id", data=ids, dtype="i4")
                if split != "test":
                    total = sum(stats["labels"][task][split].values())
                    if not total:
                        raise ValueError(f"{task}/{split} has no shared labels")
                    print(f"{task} {split}: {total:,} labels per arm", flush=True)
        for staged, path in zip(temp, paths):
            staged.replace(path)
    (out / "data_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    shared_far(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--shared-far-only", action="store_true")
    args = parser.parse_args()
    if args.shared_far_only:
        shared_far(args.out)
    else:
        run(args.out)


if __name__ == "__main__":
    main()
