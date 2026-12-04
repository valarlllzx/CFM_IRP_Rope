"""Compare training-only augmentation on the independent validation goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from models.policy import load_policy
from scripts.evaluate import paired, summarize
from scripts.solve import solve


_CONTEXT = {}


def initialize(run, physics):
    torch.set_num_threads(1)
    data, training = config("dataset"), config("train")
    _CONTEXT.update(
        env=RopeEnv(RopeScales(*data["train_physics"][physics])),
        initial=load_policy(run / "initial/checkpoint.pt"),
        refine=load_policy(run / "refine/checkpoint.pt"),
        augmented=load_policy(run / "augmented/checkpoint.pt"),
        trials=training["max_trials"], steps=training["euler_steps"], proposals=training["max_proposals"],
        threshold=data["threshold"],
    )


def run_trial(job):
    i, goal = job
    history = {}
    cache = {}
    for method in ("resampling", "refine", "augmented"):
        history[method] = solve(
            _CONTEXT["env"], goal, _CONTEXT["initial"], _CONTEXT.get(method), trials=_CONTEXT["trials"],
            seed=791 + i, steps=_CONTEXT["steps"], proposals=_CONTEXT["proposals"],
            threshold=_CONTEXT["threshold"], cache=cache)
    return {"goal_id": i, "methods": history}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/seed17"))
    parser.add_argument("--workspace", type=Path, default=Path("data/workspace_val.npz"))
    parser.add_argument("--physics", default="A", choices=config("dataset")["train_physics"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    with np.load(args.workspace) as workspace:
        if str(workspace["split"]) != "val":
            raise ValueError("expected a validation workspace")
        goals = workspace["goals"]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.run, args.physics)) as pool:
        rows = list(pool.map(run_trial, enumerate(goals), chunksize=2))
    threshold = config("dataset")["threshold"]
    limit = config("train")["max_trials"]
    metrics = {method: summarize([row["methods"][method] for row in rows], limit, threshold)
               for method in ("resampling", "refine", "augmented")}
    report = {"physics": args.physics, "goals": len(goals), "metrics": metrics,
              "paired_vs_offline": paired(rows, threshold, "augmented", "refine"),
              "paired_vs_resampling": paired(rows, threshold, "augmented", "resampling")}
    (args.run / "augmented" / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({name: result["SR"][-1] for name, result in metrics.items()}, flush=True)


if __name__ == "__main__":
    main()
