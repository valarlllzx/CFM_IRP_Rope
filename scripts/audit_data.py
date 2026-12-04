"""Check raw split disjointness, spatial split rules and exact label criteria."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import RolloutIndex, region_mask
from envs.config import config


def _errors(trajectory, ids, goals):
    residual = goals[:, None] - trajectory[ids]
    squared = np.sum(residual * residual, axis=2)
    squared[~np.isfinite(squared)] = np.inf
    locations = squared.argmin(axis=1)
    return residual[np.arange(len(ids)), locations], np.sqrt(squared.min(axis=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs/data_audit.json"))
    args = parser.parse_args()
    settings = config("dataset")
    audit = {"rollouts": {}, "initial": {}, "refinement": {}}
    seen = set()
    for split in ("train", "val", "test"):
        audit["rollouts"][split] = {}
        with h5py.File(f"data/raw/{split}.h5") as raw:
            assert raw.attrs["split"] == split
            for name, group in raw.items():
                actions = group["action"][:]
                keys = {action.tobytes() for action in actions}
                assert len(keys) == len(actions) and not (seen & keys), (split, name)
                seen.update(keys)
                audit["rollouts"][split][name] = {
                    "valid": len(actions), "numerical_rejections": int(group.attrs["simulation_rejections"])}
    for split in ("train", "val"):
        audit["initial"][split] = {}
        audit["refinement"][split] = {}
        with (h5py.File(f"data/raw/{split}.h5") as raw,
              h5py.File("data/initial/labels.h5") as initial,
              h5py.File("data/refinement/labels.h5") as refinement):
            for name, group in raw.items():
                tip, actions = group["tip_trajectory"][:], group["action"][:]
                basic = initial[split][name]
                feedback = refinement[split][name]
                for label, mode in ((basic, "initial"), (feedback, "refinement")):
                    goals = label["goal"][:]
                    assert region_mask(goals, split, settings).all()
                    audit[mode][split][name] = len(goals)
                    for left in range(0, len(goals), 5000):
                        sl = slice(left, left + 5000)
                        if mode == "initial":
                            target = label["rollout_id"][sl]
                        else:
                            previous, target = label["pair_id"][sl].T
                            assert np.all(target != previous)
                            vector, old_distance = _errors(tip, previous, goals[sl])
                            np.testing.assert_array_equal(actions[previous], label["previous"][sl])
                            np.testing.assert_allclose(vector, label["error"][sl], atol=1e-7)
                            assert np.all(old_distance > settings["threshold"])
                        np.testing.assert_array_equal(actions[target], label["action"][sl])
                        _, distance = _errors(tip, target, goals[sl])
                        if mode == "initial":
                            assert np.all(distance < settings["threshold"])
                        else:
                            assert np.all(distance + settings["improvement"] <= old_distance + 1e-6)
    with h5py.File("data/raw/test.h5") as raw, np.load("data/workspace.npz") as workspace:
        goals = workspace["goals"]
        assert region_mask(goals, "test", settings).all()
        nominal = RolloutIndex(raw["A"], settings, raw.attrs["control_dt"])
        support = [len(nominal.neighbors(goal, settings["threshold"] - 1e-6)) for goal in goals]
        assert min(support) >= settings["min_support"]
        coverage = {"A": len(support)}
        for name, group in raw.items():
            if name == "A":
                continue
            index = RolloutIndex(group, settings, raw.attrs["control_dt"])
            coverage[name] = sum(bool(len(index.neighbors(goal, settings["threshold"] - 1e-6)))
                                 for goal in goals)
        audit["tests"] = {"goals": len(goals), "minimum_nominal_goal_support": min(support),
                          "median_nominal_goal_support": float(np.median(support)),
                          "empirical_coverage_by_physics": coverage}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Data audit passed", audit["tests"], flush=True)


if __name__ == "__main__":
    main()
