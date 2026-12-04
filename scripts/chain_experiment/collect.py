"""Collect chronological teacher episodes and matched one-hop control labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import warnings

import h5py
import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.chain_experiment.prepare import Library
from scripts.chain_experiment.task import LIMITS, OUT, SETTINGS, VARIANTS, episode


LIBRARIES = {}
ENVS = {}
POLICIES = {}


def context(task, split, name, out):
    import torch
    from models.policy import load_policy

    torch.set_num_threads(1)
    if task not in POLICIES:
        path = Path("runs/seed17/initial/checkpoint.pt") if task == "ordinary" else out / "far_initial/checkpoint.pt"
        POLICIES[task] = load_policy(path)
    if name not in ENVS:
        values = config("dataset")["train_physics"][name]
        ENVS[name] = RopeEnv(RopeScales(*values))
    key = (task, split, name)
    if key not in LIBRARIES:
        with h5py.File(f"data/raw/{split}.h5") as file:
            LIBRARIES[key] = Library(file[name], file.attrs["control_dt"], task)
    return ENVS[name], POLICIES[task], LIBRARIES[key]


def search(env, task, goal, anchor, seed, *, limits=LIMITS, settings=SETTINGS):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Could not import matplotlib.pyplot")
        from cma import CMAEvolutionStrategy

    teacher = [anchor]
    inspected = []
    executions = 0
    for stage in range(settings["stages"]):
        center = np.asarray(anchor["action"])
        optimizer = CMAEvolutionStrategy(np.zeros_like(limits), 0.45, {
            "bounds": [-1, 1], "popsize": settings["population"], "seed": seed + stage,
            "verbose": -9, "verb_log": 0})
        advance = None
        for generation in range(settings["generations_per_stage"]):
            if executions + settings["population"] > settings["offline_max_executions"]:
                break
            candidates = optimizer.ask()
            scores = []
            best = None
            for delta in candidates:
                action = center + limits * np.clip(delta, -1, 1)
                trial = episode(env, goal, action, task)
                executions += trial["executed"]
                if trial["valid"]:
                    objective = trial["cost"] + 0.001 * np.sqrt(np.mean(delta**2))
                    if best is None or trial["cost"] < best["cost"]:
                        best = trial
                else:
                    objective = 10.0 + 0.001 * np.linalg.norm(delta)
                scores.append(objective)
                inspected.append({"stage": stage, "generation": generation, "action": action.tolist(),
                                  **{key: trial[key] for key in
                                     ("valid", "executed", "cost", "geometric_error_m", "success") if key in trial}})
            optimizer.tell(candidates, scores)
            if best and (best["success"] or best["cost"] <= anchor["cost"] - settings["minimum_improvement_m"]):
                advance = best
                break
        if advance is None:
            break
        assert np.all(np.abs(np.array(advance["action"]) - center) <= limits + 1e-9)
        teacher.append(advance)
        anchor = advance
        if anchor["success"]:
            break
    return teacher, inspected, executions


def controls(env, task, goal, library, teacher):
    hits = library.neighbors(goal)
    scale = np.maximum(library.actions.std(axis=0), 1e-4)
    matches, attempts = [], 0
    for state in teacher[:-1]:
        current = np.asarray(state["action"])
        distances = np.linalg.norm((library.actions[hits] - current) / scale, axis=1)
        selected = None
        for match in hits[np.argsort(distances, kind="stable")]:
            attempts += 1
            candidate = episode(env, goal, library.actions[match], task)
            if candidate["valid"] and candidate["success"]:
                selected = {"rollout_id": int(match), **candidate}
                break
        matches.append(selected)
    return matches, attempts


def run_job(job):
    from scripts.solve import choose_action

    task, split, name, goals, seed, out = job
    env, policy, library = context(task, split, name, out)
    rows = []
    for i, goal in enumerate(goals):
        actual_seed = int(np.random.SeedSequence([seed, i]).generate_state(1)[0] % (2**31 - 100))
        action, _ = choose_action(env, policy, {"goal": goal}, actual_seed, 16, 16)
        if action is None:
            rows.append({"goal": goal.tolist(), "start": "rejected"})
            continue
        anchor = episode(env, goal, action, task)
        if not anchor["valid"]:
            rows.append({"goal": goal.tolist(), "start": "numerical_failure"})
            continue
        if anchor["success"]:
            rows.append({"goal": goal.tolist(), "start": "already_hit", "teacher": [anchor]})
            continue
        teacher, inspected, evaluations = search(env, task, goal, anchor, actual_seed)
        paired, control_evaluations = controls(env, task, goal, library, teacher)
        rows.append({"goal": goal.tolist(), "start": "miss", "teacher": teacher, "paired": paired,
                     "inspected": inspected, "search_executions": evaluations,
                     "control_executions": control_evaluations})
    return split, name, rows


def jobs(task, out):
    rng = np.random.default_rng([SETTINGS["seed"], VARIANTS.index(task), 13])
    with h5py.File(out / "goal_pools.h5") as source:
        for split in ("train", "val"):
            count = SETTINGS[f"{split}_starts_per_physics"]
            for name, group in source[task][split].items():
                goals = rng.permutation(group[:])[:count]
                for i in range(0, len(goals), 3):
                    yield task, split, name, goals[i:i + 3], int(rng.integers(2**30)), out


def save_training(out, task, rows):
    by_method = {"chain": {}, "paired": {}}
    for item in rows:
        if item["start"] != "miss":
            continue
        for previous, nxt, matched in zip(item["teacher"][:-1], item["teacher"][1:], item["paired"]):
            if not matched:
                continue
            for method, target in (("chain", nxt), ("paired", matched)):
                group = by_method[method].setdefault(item["split"], {}).setdefault(item["physics"], [])
                group.append((item["goal"], previous["action"], previous["trajectory"], previous["error_vector"],
                              np.array(target["action"]) - previous["action"]))
    for method, splits in by_method.items():
        path = out / f"{task}_{method}.h5"
        temp = path.with_suffix(".partial.h5")
        with h5py.File(temp, "w") as file:
            file.attrs["action_representation"] = "delta_from_previous"
            file.attrs["trajectory_representation"] = "world_basis_relative_to_tcp"
            for split in ("train", "val"):
                if not splits.get(split):
                    raise ValueError(f"{task} requires matched {split} edges")
                root = file.create_group(split)
                for physics, labels in splits[split].items():
                    group = root.create_group(physics)
                    for key, values in zip(("goal", "previous", "trajectory", "error", "action"), zip(*labels)):
                        group.create_dataset(key, data=np.asarray(values, dtype=np.float32), compression="lzf")
        temp.replace(path)
        print(f"{task} {method} : " + ", ".join(
            f"{split} {sum(map(len, groups.values()))}" for split, groups in splits.items()), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=VARIANTS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    rows = []
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, name, batch in pool.map(run_job, jobs(args.task, args.out)):
            rows.extend(dict(item, split=split, physics=name) for item in batch)
            completed += 1
            if completed % 9 == 0:
                print(f"{args.task}: {len(rows)} starts processed", flush=True)
    raw = args.out / f"{args.task}_search.json.gz"
    temporary = raw.with_suffix(".partial.gz")
    with gzip.open(temporary, "wt", encoding="utf-8") as file:
        json.dump(rows, file, separators=(",", ":"), allow_nan=False)
    temporary.replace(raw)
    save_training(args.out, args.task, rows)


if __name__ == "__main__":
    main()
