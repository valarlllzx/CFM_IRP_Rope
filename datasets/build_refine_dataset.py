import argparse
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import RolloutIndex
from envs.config import config


def pairs(index, candidates, settings, rng, history, limit):
    goals, previous, error, action, IDs = [], [], [], [], []
    if not len(candidates):
        return (np.empty((0, 3), np.float32), np.empty((0, 12), np.float32),
                np.empty((0, 64, 3), np.float32), np.empty((0, 3), np.float32),
                np.empty((0, 12), np.float32), np.empty((0, 2), np.int32))
    action_scale = np.maximum(index.actions.std(axis=0), 1e-4)
    for goal in rng.permutation(candidates)[:limit]:
        close = index.neighbors(goal, settings["threshold"] - 1e-6)
        if not len(close):
            continue
        mid = index.neighbors(goal, 0.20)
        near_misses = np.setdiff1d(mid, close, assume_unique=True)
        near = rng.choice(near_misses, min(len(near_misses), 9), replace=False)
        broad = rng.choice(len(index.actions), min(len(index.actions), 13 - len(near)), replace=False)
        prev = np.union1d(broad, near)
        tip = index.tip[prev]
        diff = goal - tip
        distance = np.sum(diff * diff, axis=2)
        distance[~np.isfinite(distance)] = np.inf
        nearest = distance.argmin(axis=1)
        errors = diff[np.arange(len(prev)), nearest]
        failures = np.linalg.norm(errors, axis=1) > settings["threshold"]
        if not failures.any():
            continue
        for i, offset in zip(prev[failures], errors[failures]):
            difference = np.linalg.norm(offset)
            accepted = min(settings["threshold"] - 1e-6, difference - settings["improvement"])
            better = close if accepted >= settings["threshold"] - 1e-6 else index.neighbors(goal, accepted)
            if rng.random() < 0.25 and difference > settings["threshold"] + settings["improvement"]:
                farther = index.neighbors(goal, min(difference - settings["improvement"] - 1e-6, 0.10))
                partial = np.setdiff1d(farther, close, assume_unique=True)
            else:
                partial = []
            separation = np.linalg.norm((index.actions[better] - index.actions[i]) / action_scale, axis=1)
            ranked = better[np.argsort(separation, kind="stable")]
            selected = ranked[:2]
            if len(ranked) > 2:
                selected = np.r_[selected, rng.choice(ranked[2:])]
            if len(partial):
                selected = np.r_[selected, rng.choice(partial)]
            for j in selected:
                goals.append(goal)
                previous.append(index.actions[i])
                error.append(offset)
                action.append(index.actions[j])
                IDs.append((i, j))
    ids = np.array(IDs, dtype=np.int32).reshape(-1, 2)
    return (np.array(goals, dtype=np.float32).reshape(-1, 3),
            np.array(previous, dtype=np.float32).reshape(-1, 12), history[ids[:, 0]],
            np.array(error, dtype=np.float32).reshape(-1, 3),
            np.array(action, dtype=np.float32).reshape(-1, 12), ids)


def build(paths, out, max_goals, physics=None):
    settings = config("dataset")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".partial.h5")
    with h5py.File(temporary, "w") as target:
        for path in paths:
            with h5py.File(path) as raw:
                split = raw.attrs["split"]
                if split not in {"train", "val"}:
                    raise ValueError("training labels require a train or validation rollout split")
                rng = np.random.default_rng([settings["seed"], 100, int(split == "val")])
                fold = target.create_group(split)
                period = raw.attrs["control_dt"]
                names = sorted(name for name in raw if physics is None or name in physics)
                goal_pool = []
                for name in names:
                    index = RolloutIndex(raw[name], settings, period)
                    goal_pool += [point for _, point in index.relabel(split, settings, rng)]
                shared = rng.permutation(np.array(goal_pool))[:max_goals // 2]
                for name in names:
                    index = RolloutIndex(raw[name], settings, period)
                    local = np.array([point for _, point in index.relabel(split, settings, rng)]).reshape(-1, 3)
                    goals = np.concatenate([shared.reshape(-1, 3), rng.permutation(local)[:max_goals // 2]])
                    data = pairs(index, goals, settings, rng, index.tip64, max_goals)
                    output = fold.create_group(name)
                    for key, value in zip(("goal", "previous", "trajectory", "error", "action", "pair_id"), data):
                        output.create_dataset(key, data=value, compression="lzf")
                    print(f"refine {split} {name}: {len(data[0])} labels", flush=True)
            if not sum(len(group["goal"]) for group in fold.values()):
                raise ValueError(f"refinement labels are empty in {split}")
    temporary.replace(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.h5"))
    parser.add_argument("--val", type=Path, default=Path("data/raw/val.h5"))
    parser.add_argument("--out", type=Path, default=Path("data/refinement/labels.h5"))
    parser.add_argument("--max-goals", type=int, default=1200)
    parser.add_argument("--physics", nargs="+")
    args = parser.parse_args()
    build([args.train, args.val], args.out, args.max_goals, args.physics)


if __name__ == "__main__":
    main()
