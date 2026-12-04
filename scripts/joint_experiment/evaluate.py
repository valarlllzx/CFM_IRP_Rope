"""Evaluate the expanded action space with paired goals and equal rollout budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from envs.rope_env import RopeEnv
from scripts.chain_experiment.task import THRESHOLD, measure
from scripts.joint_experiment.common import EVALUATIONS, OUT, PHYSICS, SEEDS


ENVS = {}
MODELS = {}
ATTEMPTS = 5


def run(job):
    import torch

    from models.policy import load_policy
    from scripts.solve import choose_action

    task, name, index, goal, seed, out = job
    model_task = "far" if task == "far_shared" else task
    torch.set_num_threads(1)
    seed_base = int(np.random.SeedSequence([65017, seed, index]).generate_state(1)[0])
    methods = {}
    for width in (3, 5):
        key = name, width
        if key not in ENVS:
            ENVS[key] = RopeEnv(active_joints=width, settings_overrides=PHYSICS[name])
        env = ENVS[key]
        model_key = out, model_task, width, seed
        if model_key not in MODELS:
            MODELS[model_key] = load_policy(out / model_task / f"j{width}" / f"seed{seed}" / "checkpoint.pt")
        model = MODELS[model_key]
        history = []
        for i in range(ATTEMPTS):
            noise = int(np.random.SeedSequence([seed_base, i]).generate_state(1)[0])
            action, proposal = choose_action(env, model, {"goal": goal}, noise, 16, 16)
            if action is None:
                history.append({"valid": False, "executed": False, "proposals": 16,
                                "valid_proposals": proposal["valid_proposals"]})
                continue
            env.reset(goal)
            result = env.execute(action)
            row = {"valid": result["valid"], "executed": result["executed"],
                   "action": action.tolist(), "proposals": 16, "valid_proposals": proposal["valid_proposals"]}
            if result["valid"]:
                row.update(measure(result, goal, model_task))
                row["j6_deviation_rad"] = float(np.max(np.abs(result["joint_trajectory"][:, 5] - env.robot.home[5])))
                row["wrist_span_rad"] = np.ptp(result["joint_trajectory"][:, 3:5], axis=0).tolist()
                row["track_rad"] = result["tracking_error"]
            history.append(row)
            if row.get("success"):
                break
        methods[str(width)] = history
    return {"goal_id": index, "goal": goal.tolist(), "seed": seed, "methods": methods}


def hit(history, limit):
    return any(trial.get("success", False) for trial in history[:limit])


def metrics(history):
    trials = [trial for rows in history for trial in rows]
    valid = [trial for trial in trials if trial["valid"]]
    successes = [trial for trial in valid if trial["success"]]
    return {
        "tasks": len(history), "sr": [float(np.mean([hit(row, n) for row in history])) for n in (1, 3, 5)],
        "position_at_5": float(np.mean([any(t["valid"] and t["geometric_error_m"] <= THRESHOLD for t in row)
                                       for row in history])),
        "valid_proposal_rate": sum(t["valid_proposals"] for t in trials) / sum(t["proposals"] for t in trials),
        "executions": sum(t["executed"] for t in trials),
        "numerical_failures": sum(t["executed"] and not t["valid"] for t in trials),
        "median_wrist_span_rad": np.median([t["wrist_span_rad"] for t in valid], axis=0).tolist(),
        "max_j6_deviation_rad": max(t["j6_deviation_rad"] for t in valid),
        "median_tracking_rad": float(np.median([t["track_rad"] for t in valid])),
        "median_horizontal_m": float(np.median([t["horizontal_m"] for t in successes])) if successes else None,
    }


def paired(rows, limit):
    by_goal = {}
    for row in rows:
        histories = row["methods"]
        effect = int(hit(histories["5"], limit)) - int(hit(histories["3"], limit))
        by_goal.setdefault(row["goal_id"], []).append(effect)
    differences = np.array([np.mean(values) for values in by_goal.values()])
    boot = np.random.default_rng(65017).choice(differences, size=(5000, len(differences)), replace=True).mean(axis=1)
    return {"effect": float(differences.mean()), "ci95": np.quantile(boot, [0.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    start = perf_counter()
    summary = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, physics in EVALUATIONS.items():
            goals = np.load(args.out / f"{task}_goals.npy")
            summary[task] = {}
            for name in physics:
                jobs = [(task, name, i, goal, seed, args.out) for seed in SEEDS for i, goal in enumerate(goals)]
                path = args.out / f"{task}_{name}_trials.json.gz"
                if path.is_file():
                    with gzip.open(path, "rt", encoding="utf-8") as source:
                        rows = json.load(source)
                else:
                    rows = list(pool.map(run, jobs, chunksize=2))
                    tmp = path.with_suffix(".partial.gz")
                    with gzip.open(tmp, "wt", encoding="utf-8") as file:
                        json.dump(rows, file, separators=(",", ":"), allow_nan=False)
                    tmp.replace(path)
                summary[task][name] = {
                    "pooled": {j: metrics([row["methods"][j] for row in rows]) for j in ("3", "5")},
                    "per_seed": {seed: {j: metrics([r["methods"][j] for r in rows if r["seed"] == seed])
                                        for j in ("3", "5")} for seed in SEEDS},
                    "delta_sr1": paired(rows, 1), "delta_sr5": paired(rows, 5)}
                scores = {j: data["sr"] for j, data in summary[task][name]["pooled"].items()}
                print(f"{task} {name}: {scores} ({perf_counter() - start:.1f}s)", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
