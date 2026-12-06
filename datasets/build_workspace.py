"""Spatial splits and held-out 4D workspace goal pools inside the 30-deg cone."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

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


class RolloutIndex:
    def __init__(self, group, settings, period):
        self.tip = group["tip_trajectory"][:]
        self.tip64 = group["tip64"][:]
        self.actions = group["action"][:]
        self.frames = group["frames"][:]
        valid = np.arange(self.tip.shape[1])[None] < self.frames[:, None]
        velocity = np.linalg.norm(np.diff(self.tip, axis=1, prepend=self.tip[:, :1]), axis=2) / period
        travel = np.linalg.norm(self.tip - self.tip[:, :1], axis=2)
        self.dynamic = valid & (velocity >= settings["min_tip_speed"]) & (
            travel >= settings["min_tip_displacement"])
        self.ids = np.nonzero(valid)[0]
        self.points = self.tip[valid]
        self.tree = cKDTree(self.points)

    def neighbors(self, goal, radius):
        pos = np.asarray(goal, dtype=float)[:3]
        points = np.asarray(self.tree.query_ball_point(pos, radius), dtype=np.int64)
        if not len(points):
            return np.empty(0, dtype=np.int64)
        distance = np.sum((self.points[points] - pos) ** 2, axis=1)
        ordered = self.ids[points[np.argsort(distance, kind="stable")]]
        _, first = np.unique(ordered, return_index=True)
        return ordered[np.sort(first)]

    def workspace(self, settings):
        ids, frames = np.nonzero(self.dynamic)
        spatial = cells(self.tip[ids, frames], settings["voxel"])
        unique = np.unique(np.column_stack((spatial, ids)), axis=0)
        voxel, support = np.unique(unique[:, :3], axis=0, return_counts=True)
        return voxel, support


def build_cone_goals(count, split, settings, rng):
    """Sample spatially distinct 4D goals inside the 30-deg cone and ``split`` region."""
    env_cfg = config("env")
    selected = []
    while len(selected) < count:
        _, _, _, goals_4d = sample_workspace_goals(max(count * 8, 512), rng, env_cfg)
        mask = region_mask(goals_4d[:, :3], split, settings)
        for goal in goals_4d[mask]:
            if all(np.linalg.norm(goal[:3] - prior[:3]) >= settings["voxel"] for prior in selected):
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
    print(f"{len(goals)} held-out 4D {args.split} goals saved to {out}", flush=True)


if __name__ == "__main__":
    main()
