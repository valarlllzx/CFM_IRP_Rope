"""Phase 1 expert replay, Oracle@32 and equal-budget joint sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

import h5py
import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, OUT, TASKS, V1, contexts, environment, feedback, local_bank, model, read, sample, v1_path, write


SPACES = {"time3": np.arange(15, 18),
          "joint123_time12": np.array([0, 1, 2, 5, 6, 7, 10, 11, 12, 15, 16, 17]),
          "joint1234_time15": np.array([0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13, 15, 16, 17]),
          "joint12345_time18": np.arange(18)}


def expert(job):
    task, row = job
    env = environment(row["physics"])
    goal = np.asarray(row["goal"])
    replay = [episode(env, goal, state["action"], task) for state in row["chain"]]
    result = Counter(edges=len(replay) - 1)
    for j, (a, b) in enumerate(zip(replay, replay[1:])):
        if not (a["valid"] and b["valid"]):
            result["unreplayed"] += 1
            continue
        result["improved"] += b["cost"] < a["cost"]
        result["hit"] += b["success"]
        result["exact_cost"] += max(abs(a["cost"] - row["chain"][j]["cost"]),
                                    abs(b["cost"] - row["chain"][j+1]["cost"])) < 1e-10
    return task, row["split"], dict(result)


def oracle(job):
    task, row = job
    env = environment("A")
    goal = np.asarray(row["goal"])
    base = episode(env, goal, row["methods"]["5"][0]["action"], task)
    assert base["valid"] and not base["success"]
    seed = int(np.random.SeedSequence([65017, row["seed"], row["goal_id"], 32]).generate_state(1)[0])
    raw = sample(model(v1_path(task, row["seed"])), feedback(goal, base), seed, 32)
    bounded = np.clip(raw, -LIMITS, LIMITS)
    rollouts = [episode(env, goal, action, task) for action in bounded + base["action"]]
    valid = [r for r in rollouts if r["valid"]]
    teacher = local_bank(env, task, goal, base["action"], seed % (2**31 - 1), budget=32)
    best = min((r["cost"] for r in valid), default=None)
    improve = [r["valid"] and r["cost"] < base["cost"] - 0.001 for r in rollouts]
    first_valid = next((r for r in rollouts if r["executed"]), None)
    return {"task": task, "goal_id": row["goal_id"], "initial_cost_m": base["cost"], "improvement1": improve[0],
            "improvement8": any(improve[:8]), "improvement32": any(improve),
            "oracle_hit32": any(r.get("success", False) for r in valid),
            "first_valid_hit": bool(first_valid and first_valid.get("success")),
            "oracle_best_cost_m": best, "teacher_best_cost_m": teacher["best"]["cost"] if teacher["best"] else None,
            "teacher_hit32": teacher["first_hit"] is not None, "teacher_executions": teacher["executions"],
            "raw_delta": raw.tolist(), "bounded_delta": bounded.tolist(),
            "kinematic_rejects": sum(not r["executed"] for r in rollouts),
            "numeric_failures": sum(r["executed"] and not r["valid"] for r in rollouts)}


def sensitivity(job):
    task, row, name, dimensions = job
    env = environment("A")
    goal = np.asarray(row["goal"])
    anchor = episode(env, goal, row["methods"]["5"][0]["action"], task)
    assert anchor["valid"] and not anchor["success"]
    seed = 7107 + row["goal_id"] * 13
    result = local_bank(env, task, goal, anchor["action"], seed, dimensions=dimensions, budget=24)
    return {"task": task, "goal_id": row["goal_id"], "space": name, "initial_cost_m": anchor["cost"],
            "best_cost_m": result["best"]["cost"] if result["best"] else None,
            "hit": result["first_hit"] is not None, "calls_to_hit": result["first_hit"],
            "executions": result["executions"], "proposals": result["attempts"]}


def normalization(oracle_rows):
    summary = {}
    for task in TASKS:
        group = [row for row in oracle_rows if row["task"] == task]
        raw = np.concatenate([row["raw_delta"] for row in group])
        bounded = np.concatenate([row["bounded_delta"] for row in group])
        clipped = abs(raw - bounded) > 1e-9
        scales = {}
        with h5py.File(V1 / f"{task}_refinement.h5") as file:
            for key in ("trajectory", "action"):
                data = np.concatenate([r[key][:] for r in file["train"].values()])
                scales[key] = {"p0_50_100_std": np.quantile(data.std(axis=0), [0, .5, 1]).tolist(),
                               "p05_50_95_values": np.quantile(data, [.05, .5, .95]).tolist()}
                if key == "action":
                    scales[key]["per_dimension_normalized_p05_50_95"] = np.quantile(
                        data / LIMITS, [.05, .5, .95], axis=0).tolist()
        summary[task] = {"clipped_fraction": float(clipped.any(axis=1).mean()),
                         "by_dimension": clipped.mean(axis=0).tolist(),
                         "by_joint_any_waypoint": clipped[:, :15].reshape(-1, 3, 5).any(axis=1).mean(axis=0).tolist(),
                         "rms_angle_shift_rad": float(np.sqrt(np.mean((raw[:, :15] - bounded[:, :15])**2))),
                         "rms_time_shift_s": float(np.sqrt(np.mean((raw[:, 15:] - bounded[:, 15:])**2))),
                         "raw_normalized_p05_50_95": np.quantile(raw / LIMITS, [.05, .5, .95]).tolist(),
                         "per_dimension_raw_p05_50_95": np.quantile(raw / LIMITS, [.05, .5, .95], axis=0).tolist(),
                         "kinematic_rejection_rate": sum(r["kinematic_rejects"] for r in group) / len(raw),
                         "scales": scales}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("expert", "oracle", "sensitivity"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.experiment == "expert":
            jobs = [(task, row) for task in TASKS for row in read(V1 / f"{task}_episodes.json.gz")
                    if len(row["chain"]) >= 2]
            results = {task: {split: Counter() for split in ("train", "val")} for task in TASKS}
            for task, split, values in pool.map(expert, jobs, chunksize=4):
                results[task][split].update(values)
            write(OUT / "phase1/expert.json", results)
        elif args.experiment == "oracle":
            results = list(pool.map(oracle, [(task, row) for task in TASKS for row in contexts(task, 25)]))
            write(OUT / "phase1/normalization.json", normalization(results))
            write(OUT / "phase1/oracle.json.gz", results)
        else:
            jobs = [(task, row, name, dims) for task in TASKS for row in contexts(task, 50)
                    for name, dims in SPACES.items()]
            results = list(pool.map(sensitivity, jobs, chunksize=2))
            write(OUT / "phase1/sensitivity.json", results)
    print(f"Phase 1 {args.experiment} completed.", flush=True)


if __name__ == "__main__":
    main()
