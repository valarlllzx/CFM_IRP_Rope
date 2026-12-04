from pathlib import Path
import gzip
import json
import warnings

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.chain_experiment.task import episode
from scripts.joint_experiment.common import PHYSICS
from scripts.joint_refinement.common import INITIAL_OUT, LIMITS, OUT as V1


OUT = Path("runs/diagnosis_v2")
ACTIVE = 5
TASKS = ("ordinary", "far")
SEEDS = (17, 31, 75)
ENVIRONMENTS = {}
MODELS = {}
FEATURES = ("goal", "previous", "trajectory", "error")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.gz" if path.suffix == ".gz" else ".tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(temporary, "wt", encoding="utf-8") as file:
        json.dump(obj, file, allow_nan=False, separators=(",", ":") if path.suffix == ".gz" else None,
                  indent=None if path.suffix == ".gz" else 2, ensure_ascii=False)
    temporary.replace(path)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def environment(name):
    if name not in ENVIRONMENTS:
        scales = config("dataset")["train_physics"].get(name)
        ENVS = {"settle_limit": 8} | PHYSICS.get(name, {})
        ENVS.setdefault("tip_mass", 0)
        ENVIRONMENTS[name] = RopeEnv(RopeScales(*scales) if scales is not None else RopeScales(),
                                    active_joints=ACTIVE, settings_overrides=ENVS)
    return ENVIRONMENTS[name]


def model(path):
    import torch
    from models.policy import load_policy

    if path not in MODELS:
        torch.set_num_threads(1)
        MODELS[path] = load_policy(path)
    return MODELS[path]


def sample(policy, context, seed, count):
    import torch

    return policy.propose(context, torch.Generator().manual_seed(int(seed)), 16, count)


def feedback(goal, state):
    return {"goal": goal, "previous": state["action"], "trajectory": state["trajectory"],
            "error": state["error_vector"]}


def v1_path(task, seed):
    return V1 / task / f"seed{seed}" / "checkpoint.pt"


def contexts(task, count, seed=17):
    rows = read(INITIAL_OUT / f"{task}_A_trials.json.gz")
    eligible = [r for r in rows if r["seed"] == seed and r["methods"]["5"][0]["valid"]
                and not r["methods"]["5"][0]["success"]]
    ids = np.random.default_rng(6259 + TASKS.index(task)).permutation(len(eligible))[:count]
    if len(ids) != count:
        raise ValueError("insufficient held-out failures")
    return [eligible[i] for i in ids]


def local_bank(env, task, goal, parent, seed, dimensions=None, budget=32, motion=False, trace=False):
    """Bounded local CMA-ES, counting actual MuJoCo executions as the budget."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Could not import matplotlib.pyplot")
        from cma import CMAEvolutionStrategy

    indices = np.arange(len(LIMITS)) if dimensions is None else np.asarray(dimensions)
    center = np.asarray(parent)
    optimizer = CMAEvolutionStrategy(np.zeros(len(indices)), 0.45, {
        "bounds": [-1, 1], "popsize": 8, "seed": seed, "verbose": -9, "verb_log": 0})
    records, evaluations = [], 0
    best = None
    first_hit = None
    while evaluations < budget and len(records) < 3 * budget:
        candidates = optimizer.ask()
        scores = []
        for candidate in candidates:
            if evaluations >= budget or len(records) >= 3 * budget:
                break
            action = center.copy()
            action[indices] += LIMITS[indices] * np.clip(candidate, -1, 1)
            row = episode(env, goal, action, task, record_motion=motion)
            row["action"] = action.tolist()
            evaluations += row["executed"]
            scores.append(row["cost"] if row["valid"] else 10.0 + 0.001 * np.linalg.norm(candidate))
            records.append(row if trace else {key: row[key] for key in ("valid", "executed")})
            if row["valid"] and (best is None or row["cost"] < best["cost"]):
                best = row
            if row.get("success") and first_hit is None:
                first_hit = evaluations
        if len(scores) != len(candidates):
            break
        optimizer.tell(candidates, scores)
    return {"best": best, "executions": evaluations, "first_hit": first_hit, "attempts": len(records),
            "records": records if trace else None}


def render_trial(row):
    return {k: v for k, v in row.items() if k not in {"trajectory", "tip64", "tcp64", "pose64"}}


def paired_interval(differences, seed=6259):
    delta = np.asarray(differences, dtype=float)
    samples = np.random.default_rng(seed).choice(delta, size=(5000, len(delta)), replace=True).mean(axis=1)
    return {"mean": float(delta.mean()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}
