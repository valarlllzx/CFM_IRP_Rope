"""One common policy objective and held-out comparison of the two continuation stages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from models.policy import ABSOLUTE_ACTION
from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, environment, model, read, sample, write
from scripts.diagnosis_v2.critic import load as load_critic, score
from scripts.diagnosis_v2.features import observation
from scripts.joint_experiment.common import EVALUATIONS
from scripts.mixed_refinement.common import JOINT_OUT, OUT, SEEDS, STAGES


METHODS = ("resampling", "pooled", "expanded_first", "expanded")
CRITICS = {}
SELECTIONS = {}


def selection(out, stage, seed):
    key = out, stage, seed
    if key not in SELECTIONS:
        SELECTIONS[key] = read(out / stage / "selection.json")["selected"][str(seed)]
    return SELECTIONS[key]


def choose_local(env, out, seed, method, previous, goal, noise):
    stage = "expanded" if method.startswith("expanded") else "pooled"
    chosen = selection(out, stage, seed)
    return choose_refinement(env, chosen, previous, goal, noise, first=method == "expanded_first")


def refinement_options(env, chosen, previous, goal, noise, *, first=False, limit_step=True):
    obs = observation(goal, previous, "A")
    policy = model(Path(chosen["cfm"]))
    proposed = sample(policy, obs, noise, 16)
    anchor = np.asarray(previous["action"])
    if policy.action_representation == ABSOLUTE_ACTION:
        moves = proposed.astype(float)
        deltas = moves - anchor
        if limit_step:
            deltas = np.clip(deltas, -LIMITS, LIMITS)
            moves = anchor + deltas
    else:
        deltas = np.clip(proposed, -LIMITS, LIMITS) if limit_step else proposed
        moves = anchor + deltas
    indices = []
    for i, action in enumerate(moves):
        try:
            env.space.plan(action)
        except ValueError:
            continue
        indices.append(i)
    feasible = moves[indices]
    if not indices or first:
        return feasible, 0 if indices else None
    checkpoint = Path(chosen["critic"])
    if checkpoint not in CRITICS:
        CRITICS[checkpoint] = load_critic(checkpoint)
    critic, scales = CRITICS[checkpoint]
    predicted, _ = score(critic, scales, obs, deltas[indices])
    return feasible, int(predicted.argmax())


def choose_refinement(env, chosen, previous, goal, noise, *, first=False, limit_step=True):
    moves, selected = refinement_options(env, chosen, previous, goal, noise, first=first, limit_step=limit_step)
    return moves[selected] if selected is not None else None, len(moves)


def deploy(job):
    from scripts.solve import choose_action

    out, scenario, index, goal, seed = job
    env = environment(scenario)
    initial = model(out / "initial" / f"seed{seed}" / "checkpoint.pt")
    root_seed = int(np.random.SeedSequence([51342, seed, index]).generate_state(1)[0])
    initial_cache = {}
    result_cache = {}
    histories = {}
    for method in METHODS:
        previous = None
        result = []
        for step in range(5):
            noise = int(np.random.SeedSequence([root_seed, step]).generate_state(1)[0])
            tick = perf_counter()
            if previous is None or method == "resampling":
                if step not in initial_cache:
                    action, counts = choose_action(env, initial, {"goal": goal}, noise, 16, 16)
                    initial_cache[step] = action, counts["valid_proposals"], 1000 * (perf_counter() - tick)
                action, valid, elapsed = initial_cache[step]
            else:
                action, valid = choose_local(env, out, seed, method, previous, goal, noise)
                elapsed = 1000 * (perf_counter() - tick)
            if action is None:
                trial = {"valid": False, "executed": False}
            else:
                key = action.tobytes()
                if key not in result_cache:
                    result_cache[key] = episode(env, goal, action, "ordinary", record_motion=True)
                trial = result_cache[key]
            result.append({"decision_ms": elapsed, "valid_proposals": valid, "proposals": 16,
                           **{key: value for key, value in trial.items()
                              if key not in {"trajectory", "tip64", "tcp64", "pose64"}}})
            if trial["valid"]:
                previous = trial
                if previous["success"]:
                    break
        histories[method] = result
    row = histories["resampling"][0]
    for method in METHODS:
        assert histories[method][0] == row
    return {"goal_id": index, "goal": goal.tolist(), "seed": seed, "methods": histories}


def metrics(histories):
    occurrences = [row for trial in histories for row in trial]
    measured = [[row for row in trial if row["valid"]] for trial in histories]
    cost = [min(row["cost"] for row in trial) for trial in measured if trial]
    return {
        "cases": len(histories),
        "sr1": float(np.mean([trial[0].get("success", False) for trial in histories])),
        "sr5": float(np.mean([any(r.get("success", False) for r in trial) for trial in histories])),
        "strict_sr5": float(np.mean([any(r.get("far_success", False) for r in trial) for trial in histories])),
        "mean_best_cost_m": float(np.mean(cost)), "cost_coverage": len(cost),
        "valid_proposals": sum(row["valid_proposals"] for row in occurrences),
        "proposals": sum(row["proposals"] for row in occurrences),
        "executions": sum(row["executed"] for row in occurrences),
        "numerical_failures": sum(row["executed"] and not row["valid"] for row in occurrences),
        "median_decision_ms": float(np.median([row["decision_ms"] for row in occurrences])),
    }


def paired(rows, left, right):
    groups = {}
    for row in rows:
        outcomes = [any(r.get("success", False) for r in row["methods"][method]) for method in (left, right)]
        groups.setdefault(row["goal_id"], []).append(int(outcomes[0]) - int(outcomes[1]))
    values = np.array([np.mean(items) for items in groups.values()])
    draws = np.random.default_rng(51342).choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
    return {"effect": float(values.mean()), "ci95": np.quantile(draws, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    summary = {}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for source in ("ordinary", "far", "far_shared"):
            goals = np.load(JOINT_OUT / f"{source}_goals.npy")
            summary[source] = {}
            for scenario in (("A",) if source == "far_shared" else ("A", "tip_2g")):
                path = args.out / "evaluation" / f"{source}_{scenario}_trials.json.gz"
                if path.is_file():
                    rows = read(path)
                else:
                    jobs = [(args.out, scenario, i, position, seed) for seed in SEEDS for i, position in enumerate(goals)]
                    rows = list(pool.map(deploy, jobs, chunksize=2))
                    write(path, rows)
                results = {m: metrics([row["methods"][m] for row in rows]) for m in METHODS}
                summary[source][scenario] = {"methods": results, "expanded_minus_pooled": paired(rows, "expanded", "pooled"),
                                             "expanded_minus_resampling": paired(rows, "expanded", "resampling"),
                                             "expanded_critic_effect": paired(rows, "expanded", "expanded_first")}
                print(source, scenario, {method: row["sr5"] for method, row in results.items()},
                      f"{perf_counter()-start:.1f}s", flush=True)
    write(args.out / "evaluation/summary.json", summary)


if __name__ == "__main__":
    main()
