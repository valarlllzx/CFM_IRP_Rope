"""Replay the common five-joint initial action and run the 18-D feedback policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from envs.rope_env import RopeEnv
from scripts.chain_experiment.task import THRESHOLD, episode
from scripts.joint_experiment.common import EVALUATIONS, PHYSICS
from scripts.joint_experiment.evaluate import ATTEMPTS
from scripts.joint_refinement.common import ACTION_DIM, ACTIVE_JOINTS, INITIAL_OUT, LIMITS, OUT


ENVS = {}
POLICIES = {}


def candidate_actions(policy, goal, previous, seed):
    import torch

    observation = {"goal": goal, "previous": previous["action"], "trajectory": previous["trajectory"],
                   "error": previous["error_vector"]}
    generator = torch.Generator().manual_seed(seed)
    raw = policy.propose(observation, generator, 16, 1 if policy.kind == "mlp" else 16)
    bounded = np.clip(raw, -LIMITS, LIMITS)
    return bounded + previous["action"], int(np.any(abs(raw - bounded) > 1e-9, axis=1).sum())


def next_action(env, policy, goal, previous, seed):
    candidates, clipped = candidate_actions(policy, goal, previous, seed)
    accepted = []
    for i, action in enumerate(candidates):
        try:
            env.space.plan(action)
        except ValueError:
            continue
        accepted.append(i)
    action = candidates[accepted[0]] if accepted else None
    return action, len(accepted), clipped


def run(job):
    import torch

    from models.policy import load_policy

    task, physics, reference, out = job
    torch.set_num_threads(1)
    train_task = "far" if task == "far_shared" else task
    if physics not in ENVS:
        ENVS[physics] = RopeEnv(active_joints=ACTIVE_JOINTS, settings_overrides=PHYSICS[physics])
    env = ENVS[physics]
    index, seed = reference["goal_id"], reference["seed"]
    model_key = out, train_task, seed
    if model_key not in POLICIES:
        policy = load_policy(out / train_task / f"seed{seed}" / "checkpoint.pt")
        if any(policy.normalizer.stats[key][0].numel() != ACTION_DIM for key in ("action", "previous")):
            raise ValueError("refinement checkpoint must use the 18-D action and previous-action layout")
        POLICIES[model_key] = policy
    policy = POLICIES[model_key]
    goal = np.asarray(reference["goal"])
    baseline = reference["methods"]["5"]
    noise_base = int(np.random.SeedSequence([65017, seed, index]).generate_state(1)[0])
    history = []
    previous = None
    for i in range(ATTEMPTS):
        if previous is None:
            # With no usable trajectory, both policies take the same initial-policy proposal.
            recorded = baseline[i]
            trial = episode(env, goal, recorded["action"], train_task) if "action" in recorded else {
                "valid": False, "executed": False}
            assert trial["valid"] == recorded["valid"] and trial["executed"] == recorded["executed"]
            assert trial.get("success", False) == recorded.get("success", False)
            if trial["valid"]:
                np.testing.assert_allclose(trial["geometric_error_m"], recorded["geometric_error_m"], atol=1e-12)
            row = {"source": "initial", "valid_proposals": recorded["valid_proposals"], "proposals": 16}
        else:
            noise = int(np.random.SeedSequence([noise_base, i]).generate_state(1)[0])
            action, valid, clipped = next_action(env, policy, goal, previous, noise)
            trial = episode(env, goal, action, train_task) if action is not None else {
                "valid": False, "executed": False}
            if action is not None:
                assert np.all(abs(action - previous["action"]) <= LIMITS + 1e-9)
            row = {"source": "refinement", "valid_proposals": valid, "proposals": 1 if policy.kind == "mlp" else 16,
                   "clipped_proposals": clipped}
        history.append(dict(row, **{k: v for k, v in trial.items() if k != "trajectory"}))
        if trial["valid"]:
            previous = trial
            if trial["success"]:
                break
    return {"goal_id": index, "goal": reference["goal"], "seed": seed,
            "resampling": baseline, "refinement": history}


def hit(history, attempts):
    return any(trial.get("success", False) for trial in history[:attempts])


def metrics(history):
    trials = [trial for row in history for trial in row]
    best = [min((trial["geometric_error_m"] for trial in row if trial["valid"]), default=np.nan)
            for row in history]
    return {"tasks": len(history),
            "sr": [float(np.mean([hit(row, n) for row in history])) for n in (1, 3, 5)],
            "mean_best_geometric_m": float(np.nanmean(best)),
            "valid_proposal_rate": sum(t["valid_proposals"] for t in trials) / sum(t["proposals"] for t in trials),
            "executions": sum(t["executed"] for t in trials),
            "numerical_failures": sum(t["executed"] and not t["valid"] for t in trials)}


def paired(rows, missed_only=False):
    groups = {}
    for row in rows:
        baseline = row["resampling"]
        if missed_only and (not baseline[0]["valid"] or hit(baseline, 1)):
            continue
        difference = int(hit(row["refinement"], ATTEMPTS)) - int(hit(baseline, ATTEMPTS))
        groups.setdefault(row["goal_id"], []).append(difference)
    values = np.array([(sum(effects), len(effects)) for effects in groups.values()])
    sampled = values[np.random.default_rng(33117).integers(len(values), size=(5000, len(values)))].sum(axis=1)
    return {"effect": float(values[:, 0].sum() / values[:, 1].sum()),
            "ci95": np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, .975]).tolist(),
            "tasks": int(values[:, 1].sum())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    results = {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, configurations in EVALUATIONS.items():
            results[task] = {}
            for physics in configurations:
                source = INITIAL_OUT / f"{task}_{physics}_trials.json.gz"
                with gzip.open(source, "rt", encoding="utf-8") as file:
                    references = json.load(file)
                path = args.out / f"{task}_{physics}_trials.json.gz"
                if path.is_file():
                    with gzip.open(path, "rt", encoding="utf-8") as file:
                        rows = json.load(file)
                else:
                    rows = list(pool.map(run, [(task, physics, row, args.out) for row in references], chunksize=2))
                    temporary = path.with_suffix(".partial.gz")
                    with gzip.open(temporary, "wt", encoding="utf-8") as file:
                        json.dump(rows, file, separators=(",", ":"), allow_nan=False)
                    temporary.replace(path)
                methods = ("resampling", "refinement")
                collected = {method: metrics([row[method] for row in rows]) for method in methods}
                feedback = [t for row in rows for t in row["refinement"] if t["source"] == "refinement"]
                results[task][physics] = {
                    **collected, "delta": paired(rows), "delta_after_first_failure": paired(rows, True),
                    "by_seed": {seed: {m: metrics([row[m] for row in rows if row["seed"] == seed])
                                       for m in methods} for seed in sorted(set(row["seed"] for row in rows))},
                    "feedback_proposals": sum(t["proposals"] for t in feedback),
                    "clipped_proposals": sum(t["clipped_proposals"] for t in feedback),
                    "feedback_executions": sum(t["executed"] for t in feedback)}
                print(task, physics, {k: v["sr"] for k, v in collected.items()}, f"{perf_counter()-start:.1f}s", flush=True)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
