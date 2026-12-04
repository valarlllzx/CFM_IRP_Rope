"""Part 1: train the history-free distance scorer that picks one action.

The plan allows either a whole-trajectory proxy or a direct distance
predictor. Measured on this task, the trajectory form reaches ~21 cm RMSE and
does not order candidates near the 3 cm threshold, so the deployed selector is
the scalar ``DistanceScorer`` (goal + action -> predicted closest distance).

It is history-free: it sees only the action and the goal, so Part 1 stays
strictly single-shot and open loop.
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from envs.config import config
from models.delta_dynamics import FRAMES, DistanceScorer


def raw_rows(paths, physics, per_action):
    """(action, goal, min distance, tip trajectory) rows from the raw library.

    Goals are sampled from other rollouts' tip points, which reproduces the
    real deployment question: "how close would this swing pass this target?"
    """
    actions, tips = [], []
    for path in paths:
        with h5py.File(path) as file:
            for name, group in file.items():
                if physics and name not in physics:
                    continue
                actions.append(group["action"][:].astype(np.float32))
                tips.append(group["tip64"][:].astype(np.float32))
    actions, tips = np.concatenate(actions), np.concatenate(tips)
    rng = np.random.default_rng(config("dataset")["seed"])
    rows_a, rows_g, rows_d = [], [], []
    for index in range(len(actions)):
        for _ in range(per_action):
            goal = tips[rng.integers(len(tips)), rng.integers(FRAMES)]
            rows_a.append(actions[index])
            rows_g.append(goal)
            rows_d.append(np.linalg.norm(tips[index] - goal, axis=-1).min())
    return (torch.from_numpy(np.asarray(rows_a)), torch.from_numpy(np.asarray(rows_g)),
            torch.from_numpy(np.asarray(rows_d, dtype=np.float32)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, nargs="+", default=[Path("data/raw/train.h5")])
    parser.add_argument("--val", type=Path, nargs="+", default=[Path("data/raw/val.h5")])
    parser.add_argument("--out", type=Path, default=Path("runs/global_cfm/proxy"))
    parser.add_argument("--physics", nargs="+", help="restrict to these configuration groups (default: all)")
    parser.add_argument("--per-action", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--width", type=int, default=config("train")["irp"]["width"])
    parser.add_argument("--learning-rate", type=float, default=config("train")["irp"]["learning_rate"])
    parser.add_argument("--threads", type=int, default=config("train")["irp"]["threads"])
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    train = raw_rows(args.train, args.physics, args.per_action)
    valid = raw_rows(args.val, args.physics, args.per_action)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    history = []
    scorer = DistanceScorer(train[0].shape[1], args.width)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs,
                                                           eta_min=args.learning_rate / 15)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        scorer.train()
        total = torch.zeros(())
        for batch in torch.randperm(len(train[0]), generator=rng).split(args.batch_size):
            loss = (scorer(train[0][batch], train[1][batch]) - train[2][batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        scheduler.step()
        scorer.eval()
        with torch.inference_mode():
            prediction = scorer(valid[0], valid[1])
            val_loss = float((prediction - valid[2]).square().mean())
            rmse = float(val_loss ** 0.5)
            corr = float(torch.corrcoef(torch.stack((prediction, valid[2])))[0, 1])
        history.append({"epoch": epoch, "train": float(total) / len(train[0]), "validation": val_loss,
                        "rmse_m": rmse, "correlation": corr})
        if val_loss < best:
            best = val_loss
            bundle = {"kind": "distance", "weights": scorer.state_dict(), "action_dim": train[0].shape[1],
                      "width": args.width, "epoch": epoch, "validation": val_loss, "rmse_m": rmse}
            temporary = args.out / "checkpoint.tmp"
            torch.save(bundle, temporary)
            temporary.replace(args.out / "checkpoint.pt")
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"scorer epoch {epoch:3}: val rmse {100*rmse:.2f} cm, corr {corr:+.3f}, "
                  f"{time.perf_counter() - start:.0f}s", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({
        "settings": vars(args), "samples": {"train": len(train[0]), "validation": len(valid[0])},
        "history": history, "seconds": time.perf_counter() - start}, default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
