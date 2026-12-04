"""Audit second-round candidate quality on a fixed sample of first-round failures."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import numpy as np

from envs.rope_env import RopeEnv
from scripts.chain_experiment.task import episode
from scripts.joint_experiment.common import PHYSICS, SEEDS, TASKS
from scripts.joint_refinement.common import ACTIVE_JOINTS, INITIAL_OUT, OUT as MLP_OUT
from scripts.joint_refinement.evaluate import candidate_actions


OUT = Path("runs/refine_architecture")
MODELS = {}
ENV = None


def run(job):
    import torch
    from models.policy import load_policy

    task, source, out = job
    seed, goal_id = source["seed"], source["goal_id"]
    goal = np.array(source["goal"])
    common = source["methods"]["5"][0]
    global ENV
    if ENV is None:
        torch.set_num_threads(1)
        ENV = RopeEnv(active_joints=ACTIVE_JOINTS, settings_overrides=PHYSICS["A"])
    previous = episode(ENV, goal, common["action"], task)
    assert previous["valid"] and not previous["success"]
    np.testing.assert_allclose(previous["geometric_error_m"], common["geometric_error_m"], atol=1e-12)
    base_noise = int(np.random.SeedSequence([65017, seed, goal_id]).generate_state(1)[0])
    noise = int(np.random.SeedSequence([base_noise, 1]).generate_state(1)[0])
    results = {}
    for arch, directory in (("mlp", MLP_OUT), ("temporal", out / "temporal")):
        key = arch, task, seed
        if key not in MODELS:
            MODELS[key] = load_policy(directory / task / f"seed{seed}" / "checkpoint.pt")
        actions, clipped = candidate_actions(MODELS[key], goal, previous, noise)
        trace = []
        simulated = {}
        for action in actions:
            key = action.tobytes()
            if key not in simulated:
                result = episode(ENV, goal, action, task)
                simulated[key] = {k: v for k, v in result.items() if k != "trajectory"}
            trace.append(simulated[key])
        selected = next((row for row in trace if row["executed"]), None)
        hits = sum(item.get("success", False) for item in trace)
        improved = sum(row["valid"] and row["cost"] < previous["cost"] - 0.001 for row in trace)
        results[arch] = {
            "selected_hit": bool(selected and selected.get("success", False)), "oracle_hit": hits > 0,
            "any_improves": improved > 0, "best_cost_m": min(
                (item["cost"] for item in trace if item["valid"]), default=None),
            "first_cost_m": selected.get("cost") if selected else None, "clipped": clipped, "trace": trace,
        }
    return {"task": task, "seed": seed, "goal_id": goal_id, "goal": goal.tolist(),
            "previous_cost_m": previous["cost"], **results}


def plan(out):
    rng = np.random.default_rng(84132)
    for task in TASKS:
        with gzip.open(INITIAL_OUT / f"{task}_A_trials.json.gz", "rt", encoding="utf-8") as file:
            rows = json.load(file)
        for seed in SEEDS:
            eligible = [row for row in rows if row["seed"] == seed and row["methods"]["5"][0]["valid"]
                        and not row["methods"]["5"][0].get("success", False)]
            for i in rng.choice(len(eligible), 12, replace=False):
                yield task, eligible[i], out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, plan(args.out), chunksize=2))
    path = args.out / "candidates.json.gz"
    temporary = path.with_suffix(".partial.gz")
    with gzip.open(temporary, "wt", encoding="utf-8") as file:
        json.dump(rows, file, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)
    print(f"candidate audit completed on {len(rows)} common misses", flush=True)


if __name__ == "__main__":
    main()
