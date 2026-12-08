"""Summarise an obstacle label file: coverage, per-kind counts, and sanity checks.

    python -m scripts.audit_obstacle_labels --labels data/mujoco4/initial/obstacles_dense.h5
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from envs.config import ROOT


def _summary(group):
    goals = group["goal"][:]
    obs = group["obstacle"][:]
    acts = group["action"][:]
    weights = group["loss_weight"][:]
    scenes = group["scene_id"][:]
    swings = group["swing_id"][:]
    valid = obs[..., 0] > 0.5
    n_obs = valid.sum(axis=1)
    return {
        "labels": int(len(goals)),
        "unique_scenes": int(len(np.unique(scenes))),
        "unique_swings": int(len(np.unique(swings))),
        "obstacle_count_histogram": {int(k): int(v) for k, v in zip(*np.unique(n_obs, return_counts=True))},
        "empty_obstacle_labels": int((n_obs == 0).sum()),
        "goal_finite": bool(np.isfinite(goals).all()),
        "action_finite": bool(np.isfinite(acts).all()),
        "direction_unit_norm_err_max": float(np.abs(np.linalg.norm(goals[:, 3:], axis=1) - 1.0).max()),
        "loss_weight_min": float(weights.min()),
        "loss_weight_median": float(np.median(weights)),
        "loss_weight_max": float(weights.max()),
        "allow_contact_slots": int((obs[valid][:, 10] > 0.5).sum()) if valid.any() else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path,
                        default=ROOT / "data/mujoco4/initial/obstacles_dense.h5")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {"path": str(args.labels)}
    with h5py.File(args.labels) as f:
        report["attrs"] = {k: (v if isinstance(v, (int, float, str)) else str(v))
                           for k, v in f.attrs.items()}
        present = [split for split in ("train", "val") if f"{split}/A" in f]
        for split in present:
            report[split] = _summary(f[f"{split}/A"])
        if "train" in present and "val" in present:
            # scene_id is a per-file index, so compare scenes by goal position instead.
            def _scene_goals(split):
                g = f[f"{split}/A/goal"][:, :3]
                sid = f[f"{split}/A/scene_id"][:]
                _, first = np.unique(sid, return_index=True)
                return {tuple(np.round(g[i], 4)) for i in first}

            report["scene_overlap_by_goal"] = len(_scene_goals("train") & _scene_goals("val"))
            report["swing_overlap"] = len(set(f["train/A/swing_id"][:].tolist())
                                          & set(f["val/A/swing_id"][:].tolist()))
    print(json.dumps(report, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
