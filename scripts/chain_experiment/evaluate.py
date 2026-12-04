"""Paired nominal and unseen-tip-mass evaluations of the two training methods."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from envs.rope_env import RopeEnv
from scripts.chain_experiment.task import LIMITS, OUT, SETTINGS, THRESHOLD, VARIANTS, episode


PHYSICS = {"A": {}, "tip_2g": {"tip_mass": 0.002, "settle_limit": 8}}
METHODS = ("resampling", "paired", "chain", "chain_bounded")
ENVS = {}
POLICIES = {}


def load(folder, name):
    from models.policy import load_policy

    if str(folder) not in POLICIES:
        POLICIES[str(folder)] = load_policy(folder / name)
    return POLICIES[str(folder)]


def sample(env, policy, goal, previous, seed, bounded):
    import torch

    observation = {"goal": goal}
    if previous is not None:
        observation.update(previous=previous["action"], trajectory=previous["trajectory"],
                           error=previous["error_vector"])
    generator = torch.Generator().manual_seed(seed)
    proposed = policy.propose(observation, generator, 16, 16)
    if previous is not None:
        proposed = np.clip(proposed, -LIMITS, LIMITS) if bounded else proposed
        proposed = proposed + previous["action"]
    count = 0
    selected = None
    for action in proposed:
        try:
            env.space.plan(action)
        except ValueError:
            continue
        count += 1
        if selected is None:
            selected = action
    return selected, count


def rollout(env, task, goal, initial, refinement, random_base, cache, bounded=False, trials=None):
    previous = None
    history = []
    for i in range(SETTINGS["online_trials"] if trials is None else trials):
        seed = int(np.random.SeedSequence([random_base, i]).generate_state(1)[0])
        context = previous if refinement is not None else None
        first_key = (id(initial), seed)
        if context is None and first_key in cache:
            state, count = cache[first_key]
        else:
            policy = initial if context is None else refinement
            action, count = sample(env, policy, goal, context, seed, bounded)
            if action is None:
                state = {"valid": False, "executed": False}
            else:
                state = episode(env, goal, action, task)
            if context is None:
                cache[first_key] = (state, count)
        row = {"proposals": 16, "valid_proposals": count,
               **{key: value for key, value in state.items() if key != "trajectory"}}
        if previous is not None and state["valid"]:
            delta = np.abs(np.asarray(state["action"]) - previous["action"])
            row["within_local_bounds"] = bool(np.all(delta <= LIMITS + 1e-8))
            row["joint_step_rad"] = float(delta[:9].max())
            row["duration_step_s"] = float(delta[9:].max())
        history.append(row)
        if state["valid"]:
            previous = state
            if state["success"]:
                break
    return history


def run(job):
    import torch

    task, physics, goal_id, goal, seed, out = job
    torch.set_num_threads(1)
    if physics not in ENVS:
        ENVS[physics] = RopeEnv(settings_overrides=PHYSICS[physics])
    env = ENVS[physics]
    old_path = Path("runs/seed17/initial")
    initial = load(old_path if task == "ordinary" else out / "far_initial", "checkpoint.pt")
    folder = out / task / f"seed{seed}"
    chain = load(folder / "chain", "checkpoint.pt")
    paired = load(folder / "paired", "checkpoint.pt")
    random_base = int(np.random.SeedSequence([SETTINGS["seed"], seed, goal_id]).generate_state(1)[0])
    cache = {}
    histories = {}
    for method, policy in zip(METHODS, (None, paired, chain, chain)):
        histories[method] = rollout(env, task, goal, initial, policy, random_base, cache,
                                    bounded=method == "chain_bounded")
    if task == "far":
        old = load(old_path, "checkpoint.pt")
        histories["ordinary_initializer"] = rollout(env, task, goal, old, None, random_base, cache, trials=1)
    common = histories["resampling"][0]
    for method in METHODS:
        assert histories[method][0] == common
    return {"goal_id": goal_id, "goal": goal.tolist(), "seed": seed, "history": histories}


def event(history, key="success", cap=5):
    return any(row.get(key, False) for row in history[:cap])


def metrics(histories):
    valid = [[row for row in attempts if row["valid"]] for attempts in histories]
    steps = [row for attempts in valid for row in attempts if "within_local_bounds" in row]
    selected = [row for attempts in valid for row in attempts if row["success"]]
    return {
        "tasks": len(histories), "sr": [float(np.mean([event(h, cap=i) for h in histories])) for i in (1, 3, 5)],
        "geometric_hit_at_5": float(np.mean([any(r["geometric_error_m"] <= THRESHOLD for r in h) for h in valid])),
        "far_hit_at_5": float(np.mean([event(h, key="far_success") for h in histories])),
        "valid_proposals": sum(row["valid_proposals"] for h in histories for row in h),
        "proposals": sum(row["proposals"] for h in histories for row in h),
        "physical_executions": sum(row["executed"] for h in histories for row in h),
        "numerical_failures": sum(row["executed"] and not row["valid"] for h in histories for row in h),
        "within_local_bounds": sum(row["within_local_bounds"] for row in steps),
        "measured_steps": len(steps),
        "median_joint_step_rad": float(np.median([r["joint_step_rad"] for r in steps])) if steps else None,
        "median_hit_horizontal_m": float(np.median([r["horizontal_m"] for r in selected])) if selected else None,
        "median_hit_speed_m_s": float(np.median([r["speed_m_s"] for r in selected])) if selected else None,
    }


def paired_interval(rows, candidate, baseline, first_only=False, cap=5):
    grouped = {}
    for row in rows:
        h = row["history"]
        if first_only and (h[baseline][0].get("success", False) or not h[baseline][0]["valid"]):
            continue
        delta = int(event(h[candidate], cap=cap)) - int(event(h[baseline], cap=cap))
        grouped.setdefault(row["goal_id"], []).append(delta)
    sums = np.asarray([(sum(d), len(d)) for d in grouped.values()])
    rng = np.random.default_rng(2963)
    draws = sums[rng.integers(len(sums), size=(5000, len(sums)))].sum(axis=1)
    return {"effect": float(sums[:, 0].sum() / sums[:, 1].sum()),
            "ci95": np.quantile(draws[:, 0] / draws[:, 1], [0.025, .975]).tolist(),
            "tasks": int(sums[:, 1].sum())}


def test_goals(task, out):
    if task == "far":
        with np.load(out / "far_test_goals.npz") as file:
            return file["goals"]
    with h5py.File(out / "goal_pools.h5") as file:
        return file["ordinary/test/A"][:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=VARIANTS)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    goals = test_goals(args.task, args.out)
    sections = {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in PHYSICS:
            jobs = [(args.task, name, i, goal, seed, args.out) for seed in SETTINGS["refinement_seeds"]
                    for i, goal in enumerate(goals)]
            rows = list(pool.map(run, jobs, chunksize=2))
            methods = list(rows[0]["history"])
            sections[name] = {"pooled": {method: metrics([r["history"][method] for r in rows]) for method in methods},
                              "per_seed": {seed: {method: metrics([r["history"][method] for r in rows
                                                                   if r["seed"] == seed]) for method in methods}
                                           for seed in SETTINGS["refinement_seeds"]}}
            sections[name]["paired_effects"] = {
                "chain_vs_paired": paired_interval(rows, "chain", "paired"),
                "chain_vs_paired_after_initial_miss": paired_interval(rows, "chain", "paired", True),
                "chain_vs_resampling": paired_interval(rows, "chain", "resampling"),
                "bounded_chain_vs_unbounded": paired_interval(rows, "chain_bounded", "chain")}
            if args.task == "far":
                sections[name]["paired_effects"]["far_initializer_vs_ordinary_sr1"] = paired_interval(
                    rows, "resampling", "ordinary_initializer", cap=1)
            path = args.out / f"{args.task}_{name}_trials.json.gz"
            temp = path.with_suffix(".partial.gz")
            with gzip.open(temp, "wt", encoding="utf-8") as file:
                json.dump(rows, file, separators=(",", ":"), allow_nan=False)
            temp.replace(path)
            print(args.task, name, {method: row["sr"][-1] for method, row in sections[name]["pooled"].items()},
                  f"{perf_counter() - start:.1f}s", flush=True)
    (args.out / f"{args.task}_summary.json").write_text(json.dumps(sections, indent=2, allow_nan=False),
                                                      encoding="utf-8")


if __name__ == "__main__":
    main()
