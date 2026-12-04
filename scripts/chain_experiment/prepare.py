"""Relabel the existing rollouts with the far task predicate and spatial splits."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from datasets.build_workspace import region_mask
from envs.config import config
from scripts.chain_experiment.task import OUT, SETTINGS, THRESHOLD, geometry


class Library:
    def __init__(self, group, period, task):
        self.actions = group["action"][:]
        tip = group["tip_trajectory"][:]
        valid = np.arange(tip.shape[1])[None] < group["frames"][:][:, None]
        movement = geometry(tip, group["tcp_trajectory"][:], period)
        if task == "far":
            valid &= movement.far_mask()
            moving = valid
        else:
            data = config("dataset")
            moving = valid & (movement.speed >= data["min_tip_speed"]) & (
                movement.displacement >= data["min_tip_displacement"])
        self.hits = tip[valid]
        self.hit_ids = np.nonzero(valid)[0]
        self.tree = cKDTree(self.hits)
        self.goals = tip[moving]
        self.goal_ids = np.nonzero(moving)[0]

    def neighbors(self, goal, radius=THRESHOLD - 1e-6):
        indices = self.tree.query_ball_point(goal, radius)
        return np.unique(self.hit_ids[indices])

    def relabel(self, split, rng):
        data = config("dataset")
        mask = region_mask(self.goals, split, data)
        points, ids = self.goals[mask], self.goal_ids[mask]
        bounds = np.searchsorted(ids, np.arange(len(self.actions) + 1))
        for source, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
            picked = []
            for point in rng.permutation(points[left:right]):
                if all(np.linalg.norm(point - other) >= data["voxel"] for other in picked):
                    picked.append(point)
                    yield source, point
                if len(picked) == data["relabels"]:
                    break


def select_test(library, count, rng):
    points = np.array([point for _, point in library.relabel("test", rng)]).reshape(-1, 3)
    selected, support = [], []
    for point in rng.permutation(points):
        if any(np.linalg.norm(point - other) < 0.05 for other in selected):
            continue
        k = len(library.neighbors(point))
        if k < 2:
            continue
        selected.append(point)
        support.append(k)
        if len(selected) == count:
            break
    return np.asarray(selected).reshape(-1, 3), support


def refresh_far_test(out, raw_path):
    with h5py.File(raw_path) as raw:
        if raw.attrs["split"] != "test":
            raise ValueError("far goal references require independent test rollouts")
        library = Library(raw["A"], raw.attrs["control_dt"], "far")
    goals, support = select_test(library, SETTINGS["far_test_goals"], np.random.default_rng(SETTINGS["seed"] + 41))
    if not len(goals):
        raise ValueError("no supported far goals")
    np.savez_compressed(out / "far_test_goals.npz", goals=goals, support=support,
                        source=str(raw_path), reference_actions=len(library.actions))
    print(f"far test goals: {len(goals)} from {len(library.actions)} independent test actions", flush=True)


def build(out):
    rng = np.random.default_rng(SETTINGS["seed"])
    out.mkdir(parents=True, exist_ok=True)
    far_labels = out / "far_initial.h5"
    temporary = far_labels.with_suffix(".partial.h5")
    pool_path = out / "goal_pools.h5"
    with h5py.File(temporary, "w") as labels, h5py.File(pool_path.with_suffix(".partial.h5"), "w") as pools:
        for split in ("train", "val", "test"):
            with h5py.File(f"data/raw/{split}.h5") as raw:
                period = raw.attrs["control_dt"]
                for task in ("ordinary", "far"):
                    selected = pools.require_group(task).create_group(split)
                    if split == "test" and task == "ordinary":
                        with np.load("data/workspace.npz") as reference:
                            existing = reference["goals"]
                        count = SETTINGS["ordinary_test_goals"]
                        indices = np.sort(rng.choice(len(existing), count, replace=False))
                        selected.create_dataset("A", data=existing[indices])
                        continue
                    for name, file in raw.items():
                        if split == "test" and name != "A":
                            continue
                        library = Library(file, period, task)
                        if split == "test":
                            goals, support = select_test(library, SETTINGS["far_test_goals"], rng)
                            selected.create_dataset("A", data=goals)
                            selected.create_dataset("support_A", data=support)
                            print(f"far test goals: {len(goals)} with >=2 independent far hits", flush=True)
                            continue
                        pairs = list(library.relabel(split, rng))
                        goals = np.array([point for _, point in pairs], dtype=np.float32).reshape(-1, 3)
                        selected.create_dataset(name, data=np.unique(goals, axis=0), compression="lzf")
                        if task != "far":
                            continue
                        targets, actions, ids = [], [], []
                        for source, point in pairs:
                            matches = library.neighbors(point)
                            others = matches[matches != source]
                            sample = rng.choice(others, min(len(others), 7), replace=False)
                            matched = np.r_[source, sample].astype(int)
                            targets.extend([point] * len(matched))
                            actions.extend(library.actions[matched])
                            ids.extend(matched)
                        group = labels.require_group(split).create_group(name)
                        group.create_dataset("goal", data=np.asarray(targets, dtype=np.float32).reshape(-1, 3))
                        group.create_dataset("action", data=np.asarray(actions, dtype=np.float32).reshape(-1, 12))
                        group.create_dataset("rollout_id", data=ids, dtype="i4")
                        print(f"far {split} {name}: {len(goals)} goal rows, {len(ids)} labels", flush=True)
    temporary.replace(far_labels)
    pool_path.with_suffix(".partial.h5").replace(pool_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--far-test-raw", type=Path)
    args = parser.parse_args()
    if args.far_test_raw is None:
        build(args.out)
    else:
        refresh_far_test(args.out, args.far_test_raw)


if __name__ == "__main__":
    main()
