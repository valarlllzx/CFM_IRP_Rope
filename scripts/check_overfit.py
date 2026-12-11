"""Fit a handful of real labels and replay generated training actions (Part 1 sanity check)."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from datasets.dataset import Normalizer
from envs.config import DATA_DIR, RUNS_DIR, config
from envs.rope_env import RopeEnv
from envs.trajectory import goal_error
from models.initial_cfm import InitialCFM
from models.policy import Policy
from scripts.solve import choose_action


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DATA_DIR / "initial/dense_trace.h5")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "global_cfm_dense/overfit.json")
    parser.add_argument("--physics", default="A")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(81)
    rng = np.random.default_rng(81)
    generator = torch.Generator().manual_seed(81)
    with h5py.File(args.dataset) as file:
        training = file["train"][args.physics]
        goals, actions = training["goal"][:], training["action"][:]
    indices = []
    for i in rng.permutation(len(goals)):
        if all(np.linalg.norm(goals[i] - goals[j]) >= 0.30 for j in indices):
            indices.append(i)
        if len(indices) == 6:
            break
    if len(indices) != 6:
        raise ValueError("need six spatially separated training goals")
    raw = {"goal": torch.from_numpy(goals[indices]), "action": torch.from_numpy(actions[indices])}
    normalizer = Normalizer.fit(raw)
    rows = normalizer.encode(raw)
    model = InitialCFM(action_dim=actions.shape[1], goal_dim=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    repeated = {key: value.repeat(16, 1) for key, value in rows.items()}
    loss_before = model.loss(repeated, torch.Generator().manual_seed(866)).item()
    for _ in range(1700):
        optimizer.zero_grad(set_to_none=True)
        model.loss(repeated, generator).backward()
        optimizer.step()
    loss_after = model.loss(repeated, torch.Generator().manual_seed(866)).item()
    policy = Policy(model.eval(), normalizer, "initial")
    # Infer the joint mode from the label width: 3*(active_joints + 1).
    active_joints = actions.shape[1] // 3 - 1
    if 3 * (active_joints + 1) != actions.shape[1]:
        raise ValueError(f"label action width {actions.shape[1]} is not 3*(j+1)")
    env = RopeEnv(active_joints=active_joints)
    errors = []
    for i in indices:
        goal = goals[i]
        action, _ = choose_action(env, policy, {"goal": goal}, int(i), 16, 16)
        if action is None:
            errors.append(None)
            continue
        env.reset(goal)
        trial = env.execute(action, record_full=False)
        errors.append(goal_error(trial["tip_trajectory"], goal)[0] if trial["valid"] else None)
    threshold = config("dataset")["threshold"]
    hits = sum(error is not None and error <= threshold for error in errors)
    report = {"goals": goals[indices].tolist(), "loss_before": loss_before, "loss_after": loss_after,
              "error_m": errors, "threshold_m": threshold, "hits": hits}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Overfit: loss {loss_before:.4f} -> {loss_after:.4f}, "
          f"{100*threshold:.0f} cm hits {hits}/{len(errors)}", flush=True)


if __name__ == "__main__":
    main()
