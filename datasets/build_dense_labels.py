"""Part 1 dense labels. The default uses collision-checked TRACE replay.

The --legacy path below reproduces zero-simulation relabelling.

``datasets.build_initial_dataset`` mines labels but throws away almost all of
the coverage it pays for: every executed rollout carries a 64-frame tip
trajectory, and *any* dynamic frame on that trajectory is a valid goal the
action already hits at zero distance. Mining only kept ~2 labels per goal and
600 goals, so the CFM saw 1,113 rows spread over a 15 cm-region grid.

This script reuses the same trajectories (``--proxy-out`` from the miner) and
turns them into a dense label set with no simulation at all:

1. keep only dynamic frames that fall inside the **training** spatial region
   (``region_mask``), so val/test cubes stay untouched;
2. bucket those points into small voxels and keep a bounded number of
   representative trajectories per voxel, which keeps coverage dense without
   letting one repeated action dominate;
3. emit ``(goal, action)`` pairs — the action provably passes within
   ``min_tip_speed``/``min_tip_displacement`` criteria of that goal.

The result is a much denser training-goal grid at the same simulation cost.
"""

import argparse
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import cells, region_mask
from envs.config import config


def dynamic_mask(tips, settings, period):
    """Frames where the rope is genuinely swinging, not resting."""
    velocity = np.linalg.norm(np.diff(tips, axis=1, prepend=tips[:, :1]), axis=2) / period
    travel = np.linalg.norm(tips - tips[:, :1], axis=2)
    return (velocity >= settings["min_tip_speed"]) & (travel >= settings["min_tip_displacement"])


def relabel(sources, out, splits, voxel, per_voxel, limit, seed):
    settings = config("dataset")
    period = config("env")["control_dt"]
    rng = np.random.default_rng(seed)
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".partial.h5")
    with h5py.File(temporary, "w") as target:
        target.attrs.update({"voxel": voxel, "per_voxel": per_voxel, "source": "selector_rows"})
        for split in splits:
            rows_goal, rows_action, rows_voxel = [], [], []
            seen = set()
            for source in sources:
                with h5py.File(source) as file:
                    if split not in file:
                        continue
                    for group in file[split].values():
                        actions = group["action"][:]
                        tips = group["tip64"][:]
                        dynamic = dynamic_mask(tips, settings, period)
                        ids, frames = np.nonzero(dynamic)
                        if not len(ids):
                            continue
                        points = tips[ids, frames]
                        inside = region_mask(points, "train" if split == "train" else "val", settings)
                        ids, frames, points = ids[inside], frames[inside], points[inside]
                        if not len(ids):
                            continue
                        # One representative frame per (trajectory, voxel): a long
                        # swing crosses many voxels, and each crossing is a label.
                        keys = cells(points, voxel)
                        order = rng.permutation(len(keys))
                        per_cell = Counter()
                        for k in order:
                            key = tuple(keys[k])
                            if per_cell[key] >= per_voxel:
                                continue
                            if (key, int(ids[k])) in seen:
                                continue
                            per_cell[key] += 1
                            seen.add((key, int(ids[k])))
                            rows_goal.append(points[k])
                            rows_action.append(actions[ids[k]])
                            rows_voxel.append(key)
                            if limit and len(rows_goal) >= limit:
                                break
                        if limit and len(rows_goal) >= limit:
                            break
                    if limit and len(rows_goal) >= limit:
                        break
            group = target.create_group(split).create_group("A")
            group.create_dataset("goal", data=np.asarray(rows_goal, dtype=np.float32).reshape(-1, 3),
                                 compression="lzf")
            group.create_dataset("action", data=np.asarray(rows_action, dtype=np.float32).reshape(
                -1, np.asarray(rows_action).shape[-1] if rows_action else 18), compression="lzf")
            counts[split] = len(rows_goal)
            print(f"dense {split}: {len(rows_goal)} labels over "
                  f"{len({tuple(v) for v in rows_voxel})} voxels", flush=True)
    temporary.replace(out)
    print(f"wrote {out}: {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", action="store_true", help="reproduce unfiltered tip64 relabelling")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sources", type=Path, nargs="+",
                        default=[Path("data/initial/selector_rows_large.h5")])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--voxel", type=float,
                        help="goal spacing in metres; smaller = denser but more redundant")
    parser.add_argument("--per-voxel", type=int,
                        help="representative trajectories kept per voxel")
    parser.add_argument("--limit", type=int, default=0, help="cap labels per split (0 = no cap)")
    parser.add_argument("--seed", type=int, help="random seed for legacy relabelling")
    parser.add_argument("--max-train", type=int, default=25000,
                        help="TRACE mode: cap replayed unique train swings (0 = all)")
    parser.add_argument("--max-val", type=int, default=5000,
                        help="TRACE mode: cap replayed unique val swings (0 = all)")
    args = parser.parse_args()
    if args.legacy:
        relabel(args.sources, args.out or Path("data/initial/dense.h5"), args.splits,
                args.voxel if args.voxel is not None else 0.03, args.per_voxel or 2, args.limit,
                config("dataset")["seed"] if args.seed is None else args.seed)
    else:
        from datasets.build_trace_dense import build
        if args.seed is not None:
            parser.error("TRACE replay and voxel ranking are deterministic; --seed applies to --legacy")
        if len(args.sources) != 1 or args.splits != ["train", "val"] or args.limit:
            parser.error("TRACE build takes one nominal source with train/val and no --limit")
        build(args.sources[0], args.out or Path("data/initial/dense_trace.h5"), args.workers, args.voxel,
              max_train=args.max_train, max_val=args.max_val, per_voxel=args.per_voxel or 2)


if __name__ == "__main__":
    main()
