"""Collect paired actions and world-frame responses across rope environments."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.chain_experiment.task import measure
from scripts.diagnosis_v3.common import (
    JOINT_OUT, LIMITS, OUT as V3, feasible_indices, goal_key, goal_pool, initial_action, read, stable_seed, write,
)
from scripts.diagnosis_v3.control import gaussian_moves


OUT = Path("runs/diagnosis_v4/history")
V3_DDN = V3 / "phase4/dynamics.pt"
LENGTH = config("env")["length"]
TRAIN_PHYSICS = ("A", "T1", "T3", "T5", "tip_1g", "tip_3g", "length_095", "length_105")
VALIDATION_PHYSICS = ("A", "tip_1g", "length_095")
TEST_PHYSICS = ("A", "tip_2g", "length_090")
MAX_HISTORY = 4
BRANCHES = 2


@lru_cache(maxsize=2)
def rope(physics):
    scales = config("dataset")["train_physics"].get(physics, (1., 1., 1., 1.))
    overrides = {"settle_limit": 8}
    if physics.startswith("tip_"):
        overrides["tip_mass"] = float(physics.removeprefix("tip_").removesuffix("g")) / 1000
    if physics.startswith("length_"):
        overrides["length"] = LENGTH * int(physics.removeprefix("length_")) / 100
    return RopeEnv(RopeScales(*scales), active_joints=5, settings_overrides=overrides)


def throw(env, goal, action):
    if action is None:
        return {"valid": False, "executed": False}
    env.reset(goal)
    raw = env.execute(action, record_full=False, record_tcp=True)
    row = {"action": np.asarray(action).tolist(), "valid": raw["valid"], "executed": raw["executed"]}
    if not raw["valid"]:
        return row
    score = measure(raw, goal, "ordinary")
    frame = score["frame"]
    times, tip = raw["times"], raw["tip_trajectory"]
    velocity = (tip[frame] - tip[max(frame - 1, 0)]) / env.period
    row.update(tip64=raw["tip64"].tolist(), cost=score["cost"], success=score["success"],
               far_success=score["far_success"], error_vector=score["error_vector"],
               phase=float(times[frame] / times[-1]), velocity=velocity.tolist())
    return row


def goals_for_test():
    rows = []
    for source in ("ordinary", "far"):
        rows.extend((source, goal.tolist()) for goal in np.load(JOINT_OUT / f"{source}_goals.npy"))
    return rows


def planned_history(job):
    index, source, goal, base_seed = job
    goal = np.asarray(goal)
    initial = initial_action("A", goal, stable_seed(base_seed, index, 0))
    if initial is None:
        return None
    env = rope("A")
    history = []
    action = np.asarray(initial, dtype=float)
    for step in range(MAX_HISTORY):
        proposals = gaussian_moves(action, stable_seed(base_seed, index, step, 1), 16)
        ids = feasible_indices(env, proposals)
        if len(ids) < BRANCHES + 1:
            return None
        history.append({"action": action.tolist(), "candidates": proposals[ids[1:BRANCHES+1]].tolist()})
        action = proposals[ids[0]]
    return {"id": index, "source": source, "goal": goal.tolist(), "history": history}


def replay_history(job):
    split, physics, plan = job
    env = rope(physics)
    goal = np.asarray(plan["goal"])
    rounds = []
    for planned in plan["history"]:
        anchor = throw(env, goal, planned["action"])
        branches = [throw(env, goal, move) for move in planned["candidates"]]
        rounds.append({"anchor": anchor, "candidates": branches})
    return {"split": split, "physics": physics, "id": plan["id"], "source": plan["source"],
            "goal": plan["goal"], "rounds": rounds}


def audit_normalization(out, rows):
    import torch

    checkpoint = torch.load(V3_DDN, map_location="cpu", weights_only=True)
    mean, scale = [value.numpy() for value in checkpoint["normalizer"]["tip"]]
    summary = {}
    for name in sorted({row["physics"] for row in rows}):
        tip = np.asarray([bundle["anchor"]["tip64"] for row in rows if row["physics"] == name
                          for bundle in row["rounds"] if bundle["anchor"]["valid"]])
        z = np.abs((tip - mean) / scale)
        frame, axis = np.unravel_index(np.max(z, axis=0).argmax(), (64, 3))
        summary[name] = {"valid_rollouts": len(tip), "max_standardized": float(z.max()),
                         "p99_standardized": float(np.quantile(z, .99)), "fraction_above_6": float((z > 6).mean()),
                         "max_frame": int(frame), "max_axis": int(axis), "scale_m": float(scale[frame, axis]),
                         "v3_mean_m": float(mean[frame, axis]), "observed_median_m": float(np.median(tip[:, frame, axis]))}
    write(out / "normalization_audit.json", summary)


def build(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "dynamics_data.json.gz"
    if archive.exists():
        rows = read(archive)
        if not (out / "normalization_audit.json").exists():
            audit_normalization(out, rows)
        return rows
    rng = np.random.default_rng(4101)
    test_goals = goals_for_test()
    sample_test = [test_goals[i] for start in (0, 60) for i in start + rng.choice(60, 10, replace=False)]
    blocked = {goal_key(goal) for _, goal in test_goals}
    partitions = {
        "train": ([(s, g) for s, _, g in goal_pool("train", 38, 4102, blocked)], TRAIN_PHYSICS),
        "val": ([(s, g) for s, _, g in goal_pool("val", 9, 4103, blocked)], VALIDATION_PHYSICS),
        "test": (sample_test, TEST_PHYSICS),
    }
    jobs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for number, (split, (goals, physics)) in enumerate(partitions.items(), 1):
            plans = list(pool.map(planned_history,
                                  [(i, s, g, 4105 + number) for i, (s, g) in enumerate(goals)], chunksize=2))
            plans = [p for p in plans if p is not None]
            jobs.extend((split, env, plan) for env in physics for plan in plans)
        rows = []
        for i, row in enumerate(pool.map(replay_history, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 75 == 0:
                print(f"Cross-environment history replay {i}/{len(jobs)}", flush=True)
    write(archive, rows)
    audit_normalization(out, rows)
    write(out / "dynamics_data_summary.json", {
        "sequences": {split: Counter(r["physics"] for r in rows if r["split"] == split) for split in partitions},
        "actions_per_sequence": MAX_HISTORY * (1 + BRANCHES),
        "invalid_executions": sum(t["executed"] and not t["valid"] for row in rows for bundle in row["rounds"]
                                  for t in (bundle["anchor"], *bundle["candidates"])),
        "delta_limits": LIMITS.tolist(),
    })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    build(args.out, args.workers)


if __name__ == "__main__":
    main()
