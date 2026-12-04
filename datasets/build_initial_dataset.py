import argparse
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import RolloutIndex
from envs.config import config


def labels(index, split, settings, rng):
    goals, actions, ids = [], [], []
    for source, goal in index.relabel(split, settings, rng):
        near = index.neighbors(goal, settings["threshold"] - 1e-6)
        others = near[near != source]
        capacity = min(len(others), settings["max_initial_labels"] - 1)
        matched = np.r_[source, rng.choice(others, capacity, replace=False)]
        goals.extend([goal] * len(matched))
        actions.extend(index.actions[matched])
        ids.extend(matched)
    return {"goal": np.array(goals, dtype=np.float32).reshape(-1, 3),
            "action": np.array(actions, dtype=np.float32).reshape(-1, 12),
            "rollout_id": np.array(ids, dtype=np.int32)}


def build(paths, out, physics=None):
    settings = config("dataset")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".partial.h5")
    with h5py.File(temporary, "w") as target:
        for path in paths:
            with h5py.File(path) as raw:
                split = raw.attrs["split"]
                if split not in {"train", "val"}:
                    raise ValueError("training labels require a train or validation rollout split")
                rng = np.random.default_rng([settings["seed"], int(split == "val")])
                fold = target.create_group(split)
                for name, group in raw.items():
                    if physics is not None and name not in physics:
                        continue
                    index = RolloutIndex(group, settings, raw.attrs["control_dt"])
                    rows = labels(index, split, settings, rng)
                    output = fold.create_group(name)
                    for key, value in rows.items():
                        output.create_dataset(key, data=value, compression="lzf")
                    print(f"initial {split} {name}: {len(rows['goal'])} labels", flush=True)
            if not sum(len(group["goal"]) for group in fold.values()):
                raise ValueError(f"initial labels are empty in {split}")
    temporary.replace(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.h5"))
    parser.add_argument("--val", type=Path, default=Path("data/raw/val.h5"))
    parser.add_argument("--out", type=Path, default=Path("data/initial/labels.h5"))
    parser.add_argument("--physics", nargs="+")
    args = parser.parse_args()
    build([args.train, args.val], args.out, args.physics)


if __name__ == "__main__":
    main()
