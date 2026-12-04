"""Matched closed-loop scoring and generation comparisons on held-out goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import feasible_indices, hit_interval, initial_action, read, stable_seed, write
from scripts.diagnosis_v3.control import cem_search, gaussian_moves
from scripts.diagnosis_v3.dynamics import dynamics_cost
from scripts.diagnosis_v4.history_data import MAX_HISTORY, OUT, TEST_PHYSICS, V3_DDN, goals_for_test, rope, throw
from scripts.diagnosis_v4.history_dynamics import prepared
from scripts.diagnosis_v4.quick_a import CEM_BATCH, CEM_ROUNDS, OUT as QUICK_A, TRIAL_FIELDS


DDN_ARMS = {name: (name, "gaussian", True) for name in ("frozen", "clipped", "last", "history")}
CFM_ARMS = {
    "gaussian": ("gaussian", False), "cfm_last": ("last", False), "cfm_history": ("history", False),
    "gaussian_cem": ("gaussian", True), "cfm_history_cem": ("history", True),
}


def make_scorer(out, mode, history, goal):
    if mode == "frozen":
        return lambda moves: dynamics_cost(V3_DDN, history[-1], moves, goal)
    network = prepared(out, mode, history)
    return lambda moves: network.cost(moves, goal)


def choose(env, out, goal, history, seed, mode, generator, use_cem):
    anchor = np.asarray(history[-1]["action"])
    if generator == "gaussian":
        moves = gaussian_moves(anchor, seed, 16)
    else:
        from scripts.diagnosis_v4.history_cfm import cfm_moves
        moves = cfm_moves(out, generator, goal, history, seed, 16)
    score = make_scorer(out, mode, history, goal)

    def rank(proposals):
        eligible = proposals[feasible_indices(env, proposals)]
        return eligible, -score(eligible) if len(eligible) else np.empty(0)

    if use_cem:
        return cem_search(moves, anchor, rank, stable_seed(seed, 711), rounds=CEM_ROUNDS, batch_size=CEM_BATCH)
    eligible, scores = rank(moves)
    return eligible[int(scores.argmax())] if len(eligible) else None


def evaluate_case(job):
    out, index, source, goal, physics, arms = job
    env = rope(physics)
    goal = np.asarray(goal)
    cache, initial, results = {}, {}, {}
    for name, (mode, generator, use_cem) in arms.items():
        history, outcomes = [], []
        for step in range(5):
            seed = stable_seed(70451, index, step)
            if not history:
                if step not in initial:
                    initial[step] = initial_action("A", goal, seed)
                action = initial[step]
            else:
                action = choose(env, out, goal, history, seed, mode, generator, use_cem)
            if action is None:
                trial = {"valid": False, "executed": False}
            else:
                key = np.asarray(action, dtype=float).tobytes()
                if key not in cache:
                    cache[key] = throw(env, goal, action)
                trial = cache[key]
            outcomes.append({key: trial.get(key) for key in TRIAL_FIELDS})
            if trial["valid"]:
                if trial["success"]:
                    break
                history = [*history, trial][-MAX_HISTORY:]
        results[name] = outcomes
    return {"id": index, "physics": physics, "source": source, "methods": results}


def verify_frozen(rows):
    reference = {(row["id"], row["physics"]): row["methods"]["cem"]
                 for row in read(QUICK_A / "evaluation.json.gz")}
    for row in rows:
        if (row["id"], row["physics"]) not in reference:
            continue
        before = reference[(row["id"], row["physics"])]
        for actual, expected in zip(row["methods"]["frozen"], before, strict=True):
            for field in TRIAL_FIELDS:
                if field == "cost" and expected[field] is not None:
                    np.testing.assert_allclose(actual[field], expected[field], rtol=0, atol=1e-10)
                else:
                    assert actual[field] == expected[field], (row["id"], row["physics"], field)


def summarize(rows, comparisons):
    results = {}
    for physics in TEST_PHYSICS:
        cases = [row for row in rows if row["physics"] == physics]
        hits, metrics = {}, {}
        for name in cases[0]["methods"]:
            trials = [row["methods"][name] for row in cases]
            hits[name] = np.asarray([any(attempt["success"] for attempt in task) for task in trials], dtype=float)
            gains = [min((r["cost"] for r in task if r["valid"]), default=np.nan) for task in trials]
            metrics[name] = {"cases": len(cases), "hits": int(hits[name].sum()),
                             "best_cm": float(100 * np.nanmean(gains)),
                             "executions": sum(r["executed"] for task in trials for r in task)}
        results[physics] = {"methods": metrics,
                            "paired": {f"{left}_vs_{right}": hit_interval(hits[left], hits[right])
                                       for left, right in comparisons}}
    return results


def evaluate(out, phase, workers):
    if phase == "ddn":
        arms = DDN_ARMS
        comparisons = (("clipped", "frozen"), ("last", "clipped"), ("history", "clipped"), ("history", "last"))
    else:
        chosen = read(out / "dynamics_accuracy.json")["selected"]
        arms = {name: (chosen, generator, cem) for name, (generator, cem) in CFM_ARMS.items()}
        comparisons = (("cfm_history", "gaussian"), ("cfm_history", "cfm_last"),
                       ("cfm_history_cem", "gaussian_cem"))
    path = out / f"{phase}_rollouts.json.gz"
    if path.exists():
        rows = read(path)
    else:
        jobs = [(out, index, source, goal, physics, arms) for index, (source, goal) in enumerate(goals_for_test())
                for physics in TEST_PHYSICS]
        rows = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for count, row in enumerate(pool.map(evaluate_case, jobs, chunksize=2), 1):
                rows.append(row)
                if count % 45 == 0:
                    print(f"{phase} held-out closed loop {count}/{len(jobs)}", flush=True)
        assert len(rows) == 360
        if phase == "ddn":
            verify_frozen(rows)
        write(path, rows)
    summary = summarize(rows, comparisons)
    write(out / f"{phase}_closed_loop.json", {"arms": arms, "results": summary})
    print(phase, {env: {arm: row["hits"] for arm, row in data["methods"].items()}
                  for env, data in summary.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("ddn", "cfm"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    evaluate(args.out, args.phase, args.workers)


if __name__ == "__main__":
    main()
