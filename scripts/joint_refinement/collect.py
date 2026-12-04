"""Generate actual failure-to-improvement trajectories with five active joints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import h5py
import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.chain_experiment.collect import search
from scripts.chain_experiment.task import episode
from scripts.joint_experiment.common import TASKS
from scripts.joint_refinement.common import ACTION_DIM, ACTIVE_JOINTS, COUNTS, INITIAL_OUT, LIMITS, OUT, SEARCH, SEED


ENVS = {}
POLICIES = {}


def context(task, physics):
    import torch

    from models.policy import load_policy

    torch.set_num_threads(1)
    if physics not in ENVS:
        scales = RopeScales(*config("dataset")["train_physics"][physics])
        ENVS[physics] = RopeEnv(scales, active_joints=ACTIVE_JOINTS, settings_overrides={"settle_limit": 8})
    if task not in POLICIES:
        POLICIES[task] = load_policy(INITIAL_OUT / task / "j5" / "seed17" / "checkpoint.pt")
    return ENVS[physics], POLICIES[task]


def run(job):
    from scripts.solve import choose_action

    task, split, physics, goals, seed = job
    env, policy = context(task, physics)
    output = []
    for i, goal in enumerate(goals):
        noise = int(np.random.SeedSequence([seed, i]).generate_state(1)[0] % (2**31 - 100))
        action, _ = choose_action(env, policy, {"goal": goal}, noise, 16, 16)
        row = {"split": split, "physics": physics, "goal": goal.tolist(), "seed": noise}
        if action is None:
            output.append(dict(row, start="rejected", chain=[]))
            continue
        initial = episode(env, goal, action, task)
        if not initial["valid"]:
            output.append(dict(row, start="numerical_failure", chain=[]))
            continue
        if initial["success"]:
            output.append(dict(row, start="already_hit", chain=[initial]))
            continue
        chain, inspected, executed = search(env, task, goal, initial, noise, limits=LIMITS, settings=SEARCH)
        output.append(dict(row, start="miss", chain=chain, inspected=inspected, search_executions=executed))
    return output


def jobs(task):
    rng = np.random.default_rng([SEED, TASKS.index(task)])
    with h5py.File(INITIAL_OUT / f"{task}_5_labels.h5") as file:
        for split, count in COUNTS.items():
            for physics, group in file[split].items():
                goals = rng.permutation(np.unique(group["goal"][:], axis=0))[:count]
                for i in range(0, len(goals), 3):
                    yield task, split, physics, goals[i:i + 3], int(rng.integers(2**30))


def pack(path, rows):
    temporary = path.with_suffix(".partial.h5")
    with h5py.File(temporary, "w") as file:
        file.attrs.update(active_joints=ACTIVE_JOINTS, action_dim=ACTION_DIM,
                          action_representation="delta_from_previous",
                          trajectory_representation="world_basis_relative_to_tcp")
        fields = ("goal", "previous", "trajectory", "error", "action", "next_action", "next_trajectory",
                  "episode_id", "step", "previous_cost_m", "next_cost_m", "next_success")
        groups = {}
        for episode_id, row in enumerate(rows):
            for step, (previous, successor) in enumerate(zip(row["chain"], row["chain"][1:])):
                delta = np.array(successor["action"]) - previous["action"]
                assert not previous["success"] and successor["cost"] < previous["cost"]
                assert delta.shape == (ACTION_DIM,) and np.all(abs(delta) <= LIMITS + 1e-9)
                values = (row["goal"], previous["action"], previous["trajectory"], previous["error_vector"],
                          delta, successor["action"], successor["trajectory"], episode_id, step,
                          previous["cost"], successor["cost"], successor["success"])
                groups.setdefault((row["split"], row["physics"]), []).append(values)
        for (split, physics), examples in groups.items():
            group = file.require_group(split).create_group(physics)
            for key, column in zip(fields, zip(*examples)):
                dtype = {"episode_id": "i4", "step": "i2", "next_success": "?"}.get(key, "f4")
                group.create_dataset(key, data=np.asarray(column, dtype=dtype), compression="lzf")
        for split in COUNTS:
            if split not in file or not len(file[split]):
                raise ValueError(f"no improved {split} edges")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / f"{args.task}_episodes.json.gz"
    if raw.is_file():
        with gzip.open(raw, "rt", encoding="utf-8") as file:
            rows = json.load(file)
    else:
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, batch in enumerate(pool.map(run, jobs(args.task)), start=1):
                rows.extend(batch)
                if i % 10 == 0:
                    print(f"{args.task}: {len(rows)} starts processed", flush=True)
        temporary = raw.with_suffix(".partial.gz")
        with gzip.open(temporary, "wt", encoding="utf-8") as file:
            json.dump(rows, file, allow_nan=False, separators=(",", ":"))
        temporary.replace(raw)
    pack(args.out / f"{args.task}_refinement.h5", rows)
    print(f"{args.task}: {len(rows)} starts, {sum(max(0, len(row['chain']) - 1) for row in rows)} edges", flush=True)


if __name__ == "__main__":
    main()
