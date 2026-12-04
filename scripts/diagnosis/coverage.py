"""Audit action support per goal and compare spatially held-out and in-region goals."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

from datasets.build_workspace import RolloutIndex
from envs.config import config
from scripts.diagnosis.common import OUT, SEEDS, THRESHOLD, paired_ci, quantiles, stats, write
from scripts.diagnosis.pairing import records
from scripts.diagnosis.replay import first_seed, replay


def matched_test_goals(index, heldout, train_labels, settings):
    rng = np.random.default_rng(62881)
    candidates = np.array([point for _, point in index.relabel("train", settings, rng)])
    candidates = rng.permutation(np.unique(candidates, axis=0))
    candidates = candidates[cKDTree(train_labels).query(candidates)[0] > 0.001]
    support = np.array([len(index.neighbors(goal, THRESHOLD)) for goal in candidates])
    desired = np.array([len(index.neighbors(goal, THRESHOLD)) for goal in heldout])
    selected = []
    for value in desired:
        eligible = np.flatnonzero(support >= settings["min_support"])
        for i in eligible[np.argsort(np.abs(support[eligible] - value), kind="stable")]:
            point = candidates[i]
            if all(np.linalg.norm(point - other) >= settings["voxel"] for other in selected):
                selected.append(point)
                break
        else:
            raise ValueError("not enough independent in-region goals")
    return np.array(selected)


def first_action(policy, space, goal, seed):
    import torch

    actions = policy.propose({"goal": goal}, torch.Generator().manual_seed(seed), 16, 16)
    for action in actions:
        try:
            space.plan(action)
            return action
        except ValueError:
            continue
    return np.full(12, np.nan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    import torch
    from envs.trajectory import ActionSpace
    from models.policy import load_policy

    torch.set_num_threads(1)
    settings = config("dataset")
    with np.load("data/workspace.npz") as file:
        heldout = file["goals"]
    with h5py.File("data/initial/labels.h5") as file:
        training_points = np.unique(np.concatenate([g["goal"][:] for g in file["train"].values()]), axis=0)
    with h5py.File("data/raw/test.h5") as file:
        testing = RolloutIndex(file["A"], settings, file.attrs["control_dt"])
    in_region = matched_test_goals(testing, heldout, training_points, settings)
    goals = np.concatenate([heldout, in_region])
    near_train_label = cKDTree(training_points).query(goals)[0]
    near_support = np.array([len(testing.neighbors(goal, THRESHOLD)) for goal in goals])
    counts, radii, diversity, split_direction, label_multiplicity = {}, {}, {}, {}, {}
    with h5py.File("data/raw/train.h5") as raw, h5py.File("data/initial/labels.h5") as labels:
        for name, group in raw.items():
            index = RolloutIndex(group, settings, raw.attrs["control_dt"])
            neighbors = [index.neighbors(goal, THRESHOLD) for goal in goals]
            counts[name] = [len(s) for s in neighbors]
            distance, frame = index.tree.query(goals)
            radii[name] = distance.tolist()
            if name == "A":
                baseline = index.actions[index.ids[frame]]
                for i, refs in enumerate(neighbors):
                    if len(refs) < 2:
                        continue
                    refs = index.actions[refs]
                    diversity[str(i)] = [float(np.median(pdist(refs[:, :9])) / 3),
                                         float(np.median(pdist(refs[:, 9:])) / np.sqrt(3))]
                    split_direction[str(i)] = bool(np.ptp(np.sign(refs[:, 3])) > 0)
            _, freq = np.unique(labels["train"][name]["rollout_id"][:], return_counts=True)
            label_multiplicity[name] = {"raw": len(index.actions), "labeled_actions": len(freq),
                                        "labels_per_action": quantiles(freq)}
    space = ActionSpace()
    plan, observed = [], []
    for seed in SEEDS:
        policy = load_policy(Path(f"runs/seed{seed}/initial/checkpoint.pt"))
        observed.append([item["methods"]["initial"][0]["error"] for item in records(seed, "A")])
        plan.extend(first_action(policy, space, goal, first_seed(seed, i)) for i, goal in enumerate(in_region))
    fresh = replay(np.concatenate([baseline, plan]), np.concatenate([goals, np.tile(in_region, (len(SEEDS), 1))]),
                   args.workers)
    baseline_result = fresh[:len(goals), 0]
    old = np.array(observed, dtype=float)
    new = fresh[len(goals):, 0].reshape(len(SEEDS), -1)
    all_results = np.column_stack((old, new))
    aggregates = {}
    nominal_support = np.array(counts["A"])
    total_support = np.sum(list(counts.values()), axis=0)
    for block, part in (("heldout", slice(None, len(heldout))), ("in_region", slice(len(heldout), None))):
        rates = (all_results[:, part] <= THRESHOLD).mean(axis=0)
        bins = []
        for low, high in ((0, 1), (1, 5), (5, 10), (10, np.inf)):
            mask = (nominal_support[part] >= low) & (nominal_support[part] < high)
            bins.append({"min": low, "max_exclusive": high if np.isfinite(high) else None,
                         "goals": int(mask.sum()), "cfm": float(rates[mask].mean()) if mask.any() else None})
        rho, p = spearmanr(nominal_support[part], rates)
        aggregates[block] = {
            "support_nominal": quantiles(nominal_support[part]), "support_nominal_zero": int((nominal_support[part] == 0).sum()),
            "support_all": quantiles(total_support[part]), "new_raw_test_support": quantiles(near_support[part]),
            "label_distance_m": quantiles(near_train_label[part]), "baseline_predicted_m": quantiles(np.array(radii["A"])[part]),
            "baseline": stats(baseline_result[part]), "initial": stats(all_results[:, part].ravel()),
            "by_seed": {seed: stats(row[part]) for seed, row in zip(SEEDS, all_results)},
            "support_bins": bins, "spearman_rho": float(rho), "spearman_p": float(p),
        }
    output = {"sets": aggregates, "labels": label_multiplicity, "counts_by_physics": counts,
              "nominal_action_diversity_rad_s": diversity, "nominal_both_yaw_directions": split_direction,
              "matched_support_difference": quantiles(np.abs(near_support[len(heldout):] - near_support[:len(heldout)])),
              "in_region_minus_heldout_sr": paired_ci((new <= THRESHOLD).mean(axis=0), (old <= THRESHOLD).mean(axis=0))}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "coverage_raw.npz", goals=goals, initial_error=all_results,
                        nn_error=baseline_result, train_goal_distance=near_train_label,
                        raw_test_support=near_support, baseline_action=baseline)
    write("coverage", output)
    print("Coverage audit and matched nominal evaluations completed.", flush=True)


if __name__ == "__main__":
    main()
