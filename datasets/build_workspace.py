"""Spatial splits and held-out 3D workspace goal pools inside the 30-deg cone."""

import argparse
from pathlib import Path

import numpy as np

from envs.config import DATA_DIR, config
from envs.trajectory import sample_workspace_goals


def cells(points, width):
    return np.floor(points / width).astype(np.int64)


def region_mask(points, split, settings):
    pts = np.asarray(points, dtype=float)[:, :3]
    region = cells(pts, settings["region"])
    code = ((region @ np.array([73856093, 19349663, 83492791])) ^ settings["seed"]) % 100
    local = pts - region * settings["region"]
    margin = settings["split_margin"]
    interior = np.all((local >= margin) & (local < settings["region"] - margin), axis=1)
    if split == "train":
        return (code < 65) & interior
    if split == "val":
        return (code >= 65) & (code < 80) & interior
    return (code >= 80) & interior


def build_cone_goals(count, split, settings, rng):
    """Sample spatially distinct 3D goals inside the 30-deg cone and ``split`` region."""
    env_cfg = config("env")
    selected = []
    while len(selected) < count:
        goals = sample_workspace_goals(max(count * 8, 512), rng, env_cfg)
        mask = region_mask(goals, split, settings)
        for goal in goals[mask]:
            if all(np.linalg.norm(goal - prior) >= settings["voxel"] for prior in selected):
                selected.append(goal)
                if len(selected) == count:
                    break
    return np.asarray(selected, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--goals", type=int, default=100)
    args = parser.parse_args()
    settings = config("dataset")
    rng = np.random.default_rng(settings["seed"] + (101 if args.split == "val" else 202))
    goals = build_cone_goals(args.goals, args.split, settings, rng)
    out = args.out or DATA_DIR / ("workspace.npz" if args.split == "test" else "workspace_val.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, split=args.split, goals=goals)
    print(f"{len(goals)} held-out 3D {args.split} goals saved to {out}", flush=True)


if __name__ == "__main__":
    main()
