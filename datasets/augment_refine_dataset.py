"""Add failure feedback produced by Initial CFM on training goals only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from datasets.build_workspace import RolloutIndex
from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import goal_error
from models.policy import load_policy
from scripts.solve import choose_action


FIELDS = ("goal", "previous", "trajectory", "error", "action", "pair_id")


def collect(job):
    raw_path, checkpoint, name, limit = job
    torch.set_num_threads(1)
    settings, training = config("dataset"), config("train")
    scales = settings["train_physics"][name]
    env = RopeEnv(RopeScales(*scales))
    model = load_policy(checkpoint)
    rng = np.random.default_rng([settings["seed"], 433, list(settings["train_physics"]).index(name)])
    with h5py.File(raw_path) as raw:
        if raw.attrs["split"] != "train":
            raise ValueError("on-policy collection requires the training split")
        index = RolloutIndex(raw[name], settings, raw.attrs["control_dt"])
    scale = np.maximum(index.actions.std(axis=0), 1e-4)
    candidates = np.array([goal for _, goal in index.relabel("train", settings, rng)])
    rows = {key: [] for key in FIELDS}
    executions = failures = 0
    for goal in rng.permutation(candidates)[:limit]:
        action, _ = choose_action(env, model, {"goal": goal}, int(rng.integers(2**31)),
                                  training["euler_steps"], training["max_proposals"])
        if action is None:
            continue
        env.reset(goal)
        trial = env.execute(action, record_full=False)
        executions += trial["executed"]
        if not trial["valid"]:
            continue
        distance, error = goal_error(trial["tip_trajectory"], goal)
        if distance <= settings["threshold"]:
            continue
        failures += 1
        radius = min(settings["threshold"] - 1e-6, distance - settings["improvement"] - 1e-6)
        better = index.neighbors(goal, radius)
        ranked = better[np.argsort(np.linalg.norm((index.actions[better] - action) / scale, axis=1))]
        chosen = ranked[:2]
        if len(ranked) > 2:
            chosen = np.r_[chosen, rng.choice(ranked[2:])]
        for match in chosen:
            for field, value in zip(FIELDS, (goal, action, trial["tip64"], error,
                                             index.actions[match], [-1, match])):
                rows[field].append(value)
    return name, rows, executions, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw/train.h5"))
    parser.add_argument("--base", type=Path, default=Path("data/refinement/labels.h5"))
    parser.add_argument("--initial", type=Path, default=Path("runs/seed17/initial/checkpoint.pt"))
    parser.add_argument("--out", type=Path, default=Path("data/refinement/augmented.h5"))
    parser.add_argument("--goals-per-physics", type=int, default=60)
    parser.add_argument("--repeat", type=int, default=24)
    parser.add_argument("--offline-per-physics", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.goals_per_physics, args.repeat, args.offline_per_physics, args.workers) < 1:
        parser.error("counts and workers must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".partial.h5")
    with (h5py.File(args.base) as base, h5py.File(temporary, "w") as output,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        base.copy("val", output)
        target = output.create_group("train")
        jobs = [(args.raw, args.initial, name, args.goals_per_physics) for name in sorted(base["train"])]
        rng = np.random.default_rng(731)
        for name, rows, executions, failures in pool.map(collect, jobs):
            reference = base["train"][name]
            group = target.create_group(name)
            offline = np.sort(rng.choice(len(reference["goal"]),
                                         min(args.offline_per_physics, len(reference["goal"])), replace=False))
            on_policy_count = len(rows["goal"])
            for key in FIELDS:
                previous = reference[key][offline]
                addon = np.asarray(rows[key], dtype=previous.dtype).reshape((-1, *previous.shape[1:]))
                combined = np.concatenate([previous, np.tile(addon, (args.repeat,) + (1,) * (addon.ndim - 1))])
                group.create_dataset(key, data=combined, compression="lzf")
            group.attrs.update(on_policy_labels=on_policy_count, on_policy_executions=executions,
                               on_policy_failures=failures, on_policy_repeats=args.repeat)
            print(f"{name}: {on_policy_count} new labels from {failures} failures / {executions} rollouts", flush=True)
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
