"""Spatial splits and coverage from dynamically reached tip samples."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from envs.config import config


def cells(points, width):
    return np.floor(points / width).astype(np.int64)


def region_mask(points, split, settings):
    region = cells(points, settings["region"])
    code = ((region @ np.array([73856093, 19349663, 83492791])) ^ settings["seed"]) % 100
    local = points - region * settings["region"]
    margin = settings["threshold"] / 2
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
        points = np.asarray(self.tree.query_ball_point(goal, radius), dtype=np.int64)
        if not len(points):
            return np.empty(0, dtype=np.int64)
        distance = np.sum((self.points[points] - goal) ** 2, axis=1)
        ordered = self.ids[points[np.argsort(distance, kind="stable")]]
        _, first = np.unique(ordered, return_index=True)
        return ordered[np.sort(first)]

    def workspace(self, settings):
        ids, frames = np.nonzero(self.dynamic)
        spatial = cells(self.tip[ids, frames], settings["voxel"])
        unique = np.unique(np.column_stack((spatial, ids)), axis=0)
        voxel, support = np.unique(unique[:, :3], axis=0, return_counts=True)
        return voxel, support

    def relabel(self, split, settings, rng):
        voxels, support = self.workspace(settings)
        eligible = {tuple(cell) for cell in voxels[support >= settings["min_support"]]}
        ids, frames = np.nonzero(self.dynamic)
        points = self.tip[ids, frames]
        mask = region_mask(points, split, settings)
        mask &= np.fromiter((tuple(cell) in eligible for cell in cells(points, settings["voxel"])),
                            dtype=bool, count=len(points))
        ids, points = ids[mask], points[mask]
        boundaries = np.searchsorted(ids, np.arange(len(self.actions) + 1))
        for rollout, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            selected = []
            for point in rng.permutation(points[left:right]):
                if all(np.linalg.norm(point - prior) >= settings["voxel"] for prior in selected):
                    selected.append(point)
                    yield rollout, point
                if len(selected) == settings["relabels"]:
                    break


def select_goals(index, settings, count, rng, split):
    candidates = np.array([point for _, point in index.relabel(split, settings, rng)])
    selected = []
    for point in rng.permutation(candidates):
        if (all(np.linalg.norm(point - other) >= settings["voxel"] for other in selected)
                and len(index.neighbors(point, settings["threshold"] - 1e-6)) >= settings["min_support"]):
            selected.append(point)
        if len(selected) == count:
            return np.array(selected)
    raise ValueError(f"only {len(selected)} spatially distinct held-out goals for requested {count}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/test.h5"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--out", type=Path, default=Path("data/workspace.npz"))
    parser.add_argument("--goals", type=int, default=100)
    args = parser.parse_args()
    settings = config("dataset")
    output = {}
    with h5py.File(args.raw) as file:
        if file.attrs["split"] != args.split:
            raise ValueError(f"raw rollout split must be {args.split}")
        for name, group in file.items():
            index = RolloutIndex(group, settings, file.attrs["control_dt"])
            output[f"{name}_voxel"], output[f"{name}_support"] = index.workspace(settings)
            if name == "A":
                rng = np.random.default_rng(settings["seed"])
                output["goals"] = select_goals(index, settings, args.goals, rng, args.split)
    if "goals" not in output:
        raise ValueError("the nominal configuration A is required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, split=args.split, **output)
    print(f"{len(output['goals'])} held-out goals; nominal voxels: {len(output['A_voxel'])}", flush=True)


if __name__ == "__main__":
    main()
