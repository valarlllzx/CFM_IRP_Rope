"""Phase 4 matched-budget online comparisons and separate offline oracles."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import INITIAL_OUT, LIMITS, OUT, TASKS, V1, environment, feedback, model, read, sample, v1_path, write
from scripts.diagnosis_v2.critic import file_for, load, score
from scripts.diagnosis_v2.features import observation
from scripts.joint_experiment.common import EVALUATIONS


METHODS = ("resampling", "random", "mlp", "v1", "v2", "critic")
CRITICS = {}


def proposal_seed(seed, goal_id, step):
    base = int(np.random.SeedSequence([65017, seed, goal_id]).generate_state(1)[0])
    return int(np.random.SeedSequence([base, step]).generate_state(1)[0])


def compatible(env, previous, deltas):
    valid = []
    actions = deltas + np.asarray(previous["action"])
    for i, action in enumerate(actions):
        try:
            env.space.plan(action)
        except ValueError:
            continue
        valid.append(i)
    return actions, valid


def decide(env, method, goal, parent, seed, policies, variants, root, task, model_seed):
    tick = perf_counter()
    variant = variants[method] if method != "random" else None
    obs = observation(goal, parent, variant) if variant else None
    if method == "random":
        raw = np.random.default_rng(seed).uniform(-1, 1, size=(16, len(LIMITS))) * LIMITS
    else:
        policy = policies[method]
        raw = sample(policy, obs, seed, 1 if method == "mlp" else 16)
    deltas = np.clip(raw, -LIMITS, LIMITS)
    actions, indices = compatible(env, parent, deltas)
    predicted = None
    if method == "critic" and indices:
        key = (root, task, model_seed)
        if key not in CRITICS:
            CRITICS[key] = load(file_for(root, task, model_seed))
        critic, normalizer = CRITICS[key]
        improvement, _ = score(critic, normalizer, obs, deltas[indices])
        rank = int(improvement.argmax())
        chosen = indices[rank]
        predicted = float(improvement[rank])
    else:
        chosen = indices[0] if indices else None
    return (actions[chosen] if chosen is not None else None), {
        "decision_ms": 1000 * (perf_counter() - tick), "proposals": len(raw),
        "valid_proposals": len(indices), "clipped_proposals": int(np.any(abs(raw-deltas) > 1e-9, axis=1).sum()),
        "predicted_improvement_m": predicted}


def replay_history(env, task, goal, method, baseline, index, seed, root, chosen, reference_replayed):
    trained = "far" if task == "far_shared" else task
    if method in ("mlp", "v2", "critic"):
        kind = "mlp" if method == "mlp" else "cfm"
        marker = chosen[trained][kind][str(seed)]
        policies, variants = {method: model(Path(marker["checkpoint"]))}, {method: marker["variant"]}
    else:
        policies, variants = {}, {}
    previous = None
    history = []
    same = {}
    for step in range(5):
        if previous is None:
            # Original first-action policy is shared, including rare retries without usable feedback.
            if step not in reference_replayed:
                original = baseline[step]
                reread = episode(env, goal, original["action"], trained, record_motion=True) if "action" in original else {
                    "valid": False, "executed": False}
                assert original["valid"] == reread["valid"] and original.get("success", False) == reread.get("success", False)
                reference_replayed[step] = reread
            trial = reference_replayed[step]
            decision = {"decision_ms": None, "proposals": baseline[step]["proposals"],
                        "valid_proposals": baseline[step]["valid_proposals"], "source": "common_initial"}
        else:
            action, decision = decide(env, method, goal, previous, proposal_seed(seed, index, step),
                                      policies, variants, root, trained, seed)
            decision["source"] = "local"
            if action is None:
                trial = {"valid": False, "executed": False}
            else:
                key = action.tobytes()
                if key not in same:
                    same[key] = episode(env, goal, action, trained, record_motion=True)
                trial = same[key]
        history.append(dict(decision, **{key: v for key, v in trial.items()
                                         if key not in {"trajectory", "tip64", "tcp64", "pose64"}}))
        if trial["valid"]:
            previous = trial
            if trial["success"]:
                break
    return history


def run(job):
    from scripts.solve import choose_action

    task, physics, row, root = job
    env = environment(physics)
    goal = np.array(row["goal"])
    chosen = read(root / "phase3/model_selection.json")["selected"]
    histories = {"resampling": row["resampling"], "v1": row["refinement"]}
    reference_replayed = {}
    for method in ("random", "mlp", "v2", "critic"):
        histories[method] = replay_history(env, task, goal, method, row["resampling"], row["goal_id"],
                                           row["seed"], root, chosen, reference_replayed)
    timing = {}
    first = reference_replayed.get(0)
    if row["seed"] == 17 and row["goal_id"] % 5 == 0 and first and first["valid"] and not first["success"]:
        trained = "far" if task == "far_shared" else task
        seed = proposal_seed(row["seed"], row["goal_id"], 1)
        init = model(INITIAL_OUT / trained / "j5/seed17/checkpoint.pt")
        v1 = model(v1_path(trained, 17))
        start = perf_counter()
        action, _ = choose_action(env, init, {"goal": goal}, seed, 16, 16)
        timing["resampling"] = 1000 * (perf_counter() - start)
        if action is not None:
            np.testing.assert_array_equal(action, row["resampling"][1]["action"])
        start = perf_counter()
        delta = np.clip(sample(v1, feedback(goal, first), seed, 16), -LIMITS, LIMITS)
        actions, indices = compatible(env, first, delta)
        timing["v1"] = 1000 * (perf_counter() - start)
        old = row["refinement"][1]
        if indices and "action" in old:
            np.testing.assert_array_equal(actions[indices[0]], old["action"])
    return {"goal_id": row["goal_id"], "goal": goal.tolist(), "seed": row["seed"], "methods": histories,
            "reference_timing_ms": timing}


def has_hit(trials, count):
    return any(row.get("success", False) for row in trials[:count])


def metrics(histories):
    rows = [row for history in histories for row in history]
    valid = [[row for row in history if row["valid"]] for history in histories]
    changes = [a["cost"] - b["cost"] for history in valid for a, b in zip(history, history[1:])]
    minimum = [min(row["cost"] for row in history) for history in valid if history]
    timing = [row["decision_ms"] for row in rows if row.get("decision_ms") is not None]
    return {"tasks": len(histories), "sr": [float(np.mean([has_hit(h, i) for h in histories])) for i in (1, 3, 5)],
            "best_cost_m": float(np.mean(minimum)), "improvement_rate": float(np.mean(np.array(changes) > 0)),
            "mean_improvement_m": float(np.mean(changes)), "measured_changes": len(changes),
            "valid_proposal_rate": sum(row["valid_proposals"] for row in rows) / sum(row["proposals"] for row in rows),
            "median_decision_ms": float(np.median(timing)) if timing else None,
            "executions": sum(row["executed"] for row in rows),
            "numerical_failures": sum(row["executed"] and not row["valid"] for row in rows)}


def paired_delta(rows, method, reference):
    grouped = {}
    for row in rows:
        effects = row["methods"]
        number = int(has_hit(effects[method], 5)) - int(has_hit(effects[reference], 5))
        grouped.setdefault(row["goal_id"], []).append(number)
    deltas = np.array([np.mean(values) for values in grouped.values()])
    bootstrap = np.random.default_rng(71139).choice(deltas, size=(5000, len(deltas)), replace=True).mean(axis=1)
    return {"effect": float(deltas.mean()), "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    root = args.out
    start = perf_counter()
    summary = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, scenarios in EVALUATIONS.items():
            summary[task] = {}
            for physics in scenarios:
                path = root / "phase4" / f"{task}_{physics}_trials.json.gz"
                if path.is_file():
                    rows = read(path)
                else:
                    originals = read(V1 / f"{task}_{physics}_trials.json.gz")
                    jobs = [(task, physics, row, root) for row in originals]
                    rows = list(pool.map(run, jobs, chunksize=2))
                    write(path, rows)
                results = {m: metrics([row["methods"][m] for row in rows]) for m in METHODS}
                for method in ("resampling", "v1"):
                    samples = [row["reference_timing_ms"][method] for row in rows
                               if method in row.get("reference_timing_ms", {})]
                    if samples:
                        results[method]["median_decision_ms"] = float(np.median(samples))
                        results[method]["timing_subset"] = len(samples)
                summary[task][physics] = {
                    "methods": results,
                    "critic_vs_resampling": paired_delta(rows, "critic", "resampling"),
                    "critic_vs_v2": paired_delta(rows, "critic", "v2"),
                    "v2_vs_v1": paired_delta(rows, "v2", "v1")}
                print(task, physics, {k: v["sr"][-1] for k, v in results.items()},
                      f"{perf_counter() - start:.1f}s", flush=True)
    write(root / "phase4/summary.json", summary)


if __name__ == "__main__":
    main()
