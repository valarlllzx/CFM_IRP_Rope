"""Replay v2 proposals on the same 50 misses used for the v1 and CMA audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, OUT, TASKS, contexts, environment, model, read, sample, write
from scripts.diagnosis_v2.features import observation


def run(job):
    task, row, old, checkpoint, variant = job
    env = environment("A")
    goal = np.asarray(row["goal"])
    base = episode(env, goal, row["methods"]["5"][0]["action"], task, record_motion=True)
    assert base["valid"] and not base["success"]
    seed = int(np.random.SeedSequence([65017, row["seed"], row["goal_id"], 32]).generate_state(1)[0])
    deltas = sample(model(Path(checkpoint)), observation(goal, base, variant), seed, 32)
    rows = [episode(env, goal, action, task) for action in np.clip(deltas, -LIMITS, LIMITS) + base["action"]]
    best = min((r["cost"] for r in rows if r["valid"]), default=None)
    return {"task": task, "goal_id": row["goal_id"], "initial_cost_m": base["cost"],
            "v2_hit32": any(r.get("success", False) for r in rows), "v2_best_cost_m": best,
            "v2_executions": sum(r["executed"] for r in rows), "v1_hit32": old["oracle_hit32"],
            "v1_best_cost_m": old["oracle_best_cost_m"], "teacher_hit32": old["teacher_hit32"],
            "teacher_best_cost_m": old["teacher_best_cost_m"], "teacher_executions": old["teacher_executions"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    root = args.out
    prior = {(row["task"], row["goal_id"]): row for row in read(root / "phase1/oracle.json.gz")}
    selected = read(root / "phase3/model_selection.json")["selected"]
    jobs = []
    for task in TASKS:
        entry = selected[task]["cfm"]["17"]
        jobs.extend((task, row, prior[task, row["goal_id"]], entry["checkpoint"], entry["variant"])
                    for row in contexts(task, 25))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, jobs, chunksize=2))
    write(root / "phase4/oracle.json", rows)
    print("Phase 4 offline Oracle and expert comparison saved.", flush=True)


if __name__ == "__main__":
    main()
