"""Check TRACE dataset integrity, spatial split rules and cone workspace bounds."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import region_mask
from envs.config import DATA_DIR, RUNS_DIR, config
from envs.trajectory import workspace_cone_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "data_audit.json")
    args = parser.parse_args()
    settings = config("dataset")
    env_cfg = config("env")
    audit = {"initial": {}, "attrs": {}}
    with h5py.File(DATA_DIR / "initial/dense_trace.h5") as initial:
        audit["attrs"] = {k: (v.tolist() if hasattr(v, "tolist") else v)
                          for k, v in initial.attrs.items()}
        seen_actions = set()
        for split in ("train", "val"):
            audit["initial"][split] = {}
            for name, labels in initial[split].items():
                trace = initial[f"trajectories/{split}/{name}"]
                goals = labels["goal"][:]
                actions = labels["action"][:]
                ids = labels["trajectory_id"][:]
                frames = labels["frame"][:]
                offsets = trace["offsets"][:]
                assert np.all((frames >= 0) & (frames < offsets[ids + 1] - offsets[ids]))
                assert goals.shape[1] == 3
                assert region_mask(goals, split, settings).all()
                assert workspace_cone_mask(goals, env_cfg).all()
                np.testing.assert_array_equal(trace["action"][:][ids], actions)
                np.testing.assert_array_equal(trace["rope_nodes"][:, -1][offsets[ids] + frames], goals)
                keys = {row.tobytes() for row in trace["action"][:]}
                if split == "train":
                    seen_actions.update(keys)
                else:
                    assert not (seen_actions & keys), "train and val share swing actions"
                curv = trace["curvature_m_inv"][:]
                spd = trace["peak_speed_m_s"][:]
                audit["initial"][split][name] = {
                    "labels": len(goals),
                    "swings": len(trace["action"]),
                    "median_curvature_m_inv": float(np.median(curv)),
                    "median_peak_speed_m_s": float(np.median(spd)),
                }
    with np.load(DATA_DIR / "workspace.npz") as workspace:
        goals = workspace["goals"]
        assert goals.shape[1] == 3
        assert region_mask(goals, "test", settings).all()
        assert workspace_cone_mask(goals, env_cfg).all()
        audit["tests"] = {"goals": len(goals), "goal_dim": int(goals.shape[1])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Data audit passed", audit, flush=True)


if __name__ == "__main__":
    main()
