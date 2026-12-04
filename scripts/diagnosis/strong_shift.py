"""Replay the original seed-17 policies under larger diagnosed physics shifts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.diagnosis.common import OUT, THRESHOLD, paired_ci, quantiles, stats, write


CONDITIONS = {"bend_10": (RopeScales(bend=10), {}),
              "length_0.9": (RopeScales(), {"length": 0.54}),
              "tip_g_2": (RopeScales(), {"tip_mass": 0.002})}
_CONTEXT = {}


def evaluate(job):
    import torch
    from models.policy import load_policy
    from scripts.solve import solve

    name, ids, goals = job
    if "initial" not in _CONTEXT:
        torch.set_num_threads(1)
        for method in ("initial", "refine"):
            _CONTEXT[method] = load_policy(Path(f"runs/seed17/{method}/checkpoint.pt"))
    if name not in _CONTEXT:
        scale, settings = CONDITIONS[name]
        _CONTEXT[name] = RopeEnv(scale, settings_overrides=settings | {"settle_limit": 8})
    env = _CONTEXT[name]
    limit = config("train")["max_trials"]
    output = np.full((len(ids), 2, limit), np.nan)
    for i, (goal_id, goal) in enumerate(zip(ids, goals)):
        seed = int(np.random.SeedSequence([17, goal_id, 128]).generate_state(1)[0])
        cache = {}
        for policy, feedback in enumerate((None, _CONTEXT["refine"])):
            history = solve(env, goal, _CONTEXT["initial"], feedback, trials=limit, seed=seed, steps=16,
                            proposals=16, threshold=THRESHOLD, cache=cache)
            for t, trial in enumerate(history):
                if trial["error"] is not None:
                    output[i, policy, t] = trial["error"]
            if policy == 1:
                np.testing.assert_array_equal(output[i, 0, 0], output[i, 1, 0])
    return name, ids, output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with np.load("data/workspace.npz") as source:
        goals = source["goals"]
    jobs = [(name, np.arange(i, min(i+5, len(goals))), goals[i:i+5])
            for name in CONDITIONS for i in range(0, len(goals), 5)]
    arrays = {name: np.full((len(goals), 2, 5), np.nan) for name in CONDITIONS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, ids, data in pool.map(evaluate, jobs):
            arrays[name][ids] = data
    results = {}
    with np.load(OUT / "physics_raw.npz") as calibration:
        for name, data in arrays.items():
            reachable = (calibration[f"{name}_errors"] <= THRESHOLD).any(axis=0)
            best = np.min(np.where(np.isfinite(data), data, np.inf), axis=2)
            first = data[:, 0, 0]
            results[name] = {
                "first": stats(first), "resampling": stats(best[:, 0]), "refine": stats(best[:, 1]),
                "delta_sr5": paired_ci(best[:, 1] <= THRESHOLD, best[:, 0] <= THRESHOLD),
                "empirically_reachable": int(reachable.sum()),
                "reachable_resampling": stats(best[reachable, 0]), "reachable_refine": stats(best[reachable, 1]),
                "paired_best_error_change_m": quantiles(best[:, 1] - best[:, 0]),
            }
    np.savez_compressed(OUT / "strong_shift_raw.npz", **arrays)
    write("strong_shift", results)
    print("Strong-shift policy replay completed.", flush=True)


if __name__ == "__main__":
    main()
