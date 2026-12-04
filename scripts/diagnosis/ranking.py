"""Score the same 16 valid-or-invalid CFM proposals with a train-only proxy and an oracle."""

import argparse
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

from datasets.build_workspace import RolloutIndex
from envs.config import config
from scripts.diagnosis.common import OUT, THRESHOLD, paired_ci, quantiles, stats, write
from scripts.diagnosis.replay import first_seed, replay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    import torch
    from envs.trajectory import ActionSpace
    from models.policy import load_policy

    torch.set_num_threads(1)
    settings = config("dataset")
    with h5py.File("data/raw/train.h5") as raw:
        training = RolloutIndex(raw["A"], settings, raw.attrs["control_dt"])
    with np.load("data/workspace.npz") as file:
        goal_ids = np.sort(np.random.default_rng(913).choice(len(file["goals"]), 50, replace=False))
        goals = file["goals"][goal_ids]
    torch_seed = 17
    model = load_policy(Path(f"runs/seed{torch_seed}/initial/checkpoint.pt"))
    space = ActionSpace()
    scale = training.actions.std(axis=0).clip(min=1e-4)
    tree = cKDTree(training.actions / scale)
    proposals, predictions, first, rank = [], [], [], []
    for index, goal in zip(goal_ids, goals):
        noise = torch.Generator().manual_seed(first_seed(torch_seed, int(index)))
        candidates = model.propose({"goal": goal}, noise, 16, 16)
        distances, neighbors = tree.query(candidates / scale, k=5)
        weights = 1 / np.maximum(distances, 1e-4)
        delta = training.tip[neighbors] - goal
        squared = np.sum(delta * delta, axis=-1)
        squared[~np.isfinite(squared)] = np.inf
        scores = np.average(np.sqrt(squared.min(axis=-1)), axis=-1, weights=weights)
        for i, action in enumerate(candidates):
            try:
                space.plan(action)
            except ValueError:
                scores[i] = np.inf
        valid = np.flatnonzero(np.isfinite(scores))
        assert len(valid)
        first.append(valid[0])
        rank.append(scores.argmin())
        proposals.append(candidates)
        predictions.append(scores)
    proposed = np.array(proposals)
    runs = replay(proposed.reshape(-1, 12), np.repeat(goals, 16, axis=0), args.workers)
    errors = runs[:, 0].reshape(len(goals), 16)
    preexisting = np.array(predictions)
    valid = np.isfinite(preexisting)
    rows = np.arange(len(goals))
    results = {"first_valid": errors[rows, first], "train_proxy": errors[rows, rank],
               "oracle16": np.minimum.reduce(np.where(np.isfinite(errors), errors, np.inf), axis=1)}
    assert np.isfinite(results["oracle16"]).all()
    oracle5 = []
    for err, mask in zip(errors, valid):
        oracle5.append(np.min(np.where(np.isfinite(err[mask][:5]), err[mask][:5], np.inf)))
    results["oracle5"] = np.array(oracle5)
    per_goal_p = (errors <= THRESHOLD).sum(axis=1) / valid.sum(axis=1)
    baseline = results["first_valid"] <= THRESHOLD
    summary = {"n_goals": len(goals), "seed": torch_seed, "methods": {k: stats(v) for k, v in results.items()},
               "paired_proxy_minus_first": paired_ci(results["train_proxy"] <= THRESHOLD, baseline),
               "valid_proposals": int(valid.sum()), "numeric_failures": int((valid & ~np.isfinite(errors)).sum()),
               "p_i": quantiles(per_goal_p), "p_mean": float(per_goal_p.mean()),
               "iid_homogeneous_sr5": float(1 - (1 - per_goal_p.mean())**5),
               "iid_goal_specific_sr5_plugin": float(np.mean(1 - (1 - per_goal_p)**5))}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "ranking_raw.npz", goals=goals, goal_ids=goal_ids, actions=proposed,
                        predicted_error=preexisting, actual_error=errors, first=first, rank=rank)
    write("ranking", summary)
    print("Candidate scoring completed.", flush=True)


if __name__ == "__main__":
    main()
