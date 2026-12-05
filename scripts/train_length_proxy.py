"""Fit a length response to a frozen nominal trajectory proxy using paired swings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from envs.config import config
from envs.rope_env import RopeEnv
from models.delta_dynamics import ForwardProxy, LengthForwardProxy


def paired_swings(job):
    actions, lengths = job
    envs = [RopeEnv(active_joints=actions.shape[1] // 3 - 1,
                    settings_overrides={"length": length, "settle_limit": 8}) for length in lengths]
    rows = []
    for action in actions:
        tips = []
        for env in envs:
            env.reset()
            result = env.execute(action, record_full=False, record_collision=False)
            if not result["valid"]:
                break
            tips.append(result["tip64"])
        if len(tips) == 2:
            rows.append((action, (tips[1] - tips[0]) / (lengths[1] - lengths[0])))
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--base", type=Path, default=Path("runs/global_cfm_dense/proxy_traj_wide/checkpoint.pt"))
    cli.add_argument("--labels", type=Path, default=Path("data/initial/dense.h5"))
    cli.add_argument("--out", type=Path, default=Path("runs/part1_controlled/length_proxy/checkpoint.pt"))
    cli.add_argument("--actions", type=int, default=768)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--seed", type=int, default=17)
    args = cli.parse_args()
    if min(args.actions, args.workers) < 1:
        cli.error("actions and workers must be positive")
    torch.set_num_threads(1)
    base = torch.load(args.base, map_location="cpu", weights_only=True)
    if base["kind"] != "trajectory":
        cli.error("base must be a nominal trajectory checkpoint")
    reference = config("env")["length"]
    lengths = (reference * 0.95, reference * 1.05)
    model = LengthForwardProxy(base["action_dim"], base["width"], reference)
    nominal = ForwardProxy(model.action_dim, model.width)
    nominal.load_state_dict(base["weights"])
    model.load_state_dict(nominal.state_dict(), strict=False)
    with h5py.File(args.labels) as file:
        actions = np.unique(file["train/A/action"][:], axis=0)
    if actions.shape[1] != model.action_dim or len(actions) < args.actions:
        cli.error("training actions must match the base model and requested sample size")
    ids = np.random.default_rng(args.seed).choice(len(actions), args.actions, replace=False)
    chunks = np.array_split(actions[ids], min(args.workers, args.actions))
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        rows = [row for batch in pool.map(paired_swings, [(chunk, lengths) for chunk in chunks])
                for row in batch]
    if not rows:
        raise ValueError("no paired swings completed")
    actions, targets = [torch.tensor(np.stack(column), dtype=torch.float32) for column in zip(*rows)]
    with torch.no_grad():
        features = model.features(actions, nominal(actions))
        model.feature_center.copy_(features.mean(0))
        model.feature_scale.copy_(features.std(0, unbiased=False).clamp_min(0.01))
        x = model.design(features).double()
        penalty = torch.eye(x.shape[1], dtype=x.dtype)
        penalty[-1, -1] = 0
        model.slope.copy_(torch.linalg.solve(x.T @ x + penalty, x.T @ targets.flatten(1).double()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    torch.save(dict(kind="length_trajectory", action_dim=model.action_dim, width=model.width,
                    weights=model.state_dict(), reference_length=reference, lengths=lengths,
                    pairs=len(rows), seed=args.seed, base=str(args.base)), tmp)
    tmp.replace(args.out)
    print(f"{len(rows)}/{len(ids)} complete pairs at {lengths} m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
