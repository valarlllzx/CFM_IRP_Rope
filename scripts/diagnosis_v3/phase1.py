"""Matched full-candidate replay and critic distribution audit without new fits."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr

from scripts.diagnosis_v2.common import local_bank, render_trial
from scripts.diagnosis_v3.common import (
    ABSOLUTE, LIMITS, MIXED, OUT, SEED, SUCCESS, action_trials, actions, critic_scores, environment, episode,
    existing_goals, goal_key, goal_pool, hit_interval, initial_action, observation, read, selected, stable_seed, write,
)


METHODS = ("G1_uniform", "G2_gaussian", "G3_expanded_delta", "G4_success_delta",
           "G5_absolute_local", "G6_absolute_global", "G7_cma")
BUDGET = 32


def initial_failure(job):
    index, source, physics, goal = job
    goal = np.asarray(goal, dtype=np.float32)
    action = initial_action(physics, goal, stable_seed(70381, index))
    if action is None:
        return source, "no_plan", None
    parent = episode(environment(physics), goal, action, "ordinary", record_motion=True)
    if not parent["valid"] or parent["success"]:
        return source, "initial_hit" if parent.get("success") else "invalid", None
    return source, "failed", {"id": index, "source": source, "physics": physics,
                               "goal": goal.tolist(), "previous": parent}


def collect_contexts(pool):
    candidates = goal_pool("val", 70, 70380, existing_goals())
    counts = Counter()
    rows = []
    for source, status, row in pool.map(initial_failure, [(i, *r) for i, r in enumerate(candidates)], chunksize=2):
        if row is not None and counts[source, "accepted"] < 50:
            counts[source, "accepted"] += 1
            rows.append(row)
        counts[source, status] += 1
    assert len(rows) == 100 and len({goal_key(r["goal"]) for r in rows}) == 100, counts
    print(f"Frozen 100 distinct failures: {counts}", flush=True)
    return rows


def trial_bank(context):
    index = context["id"]
    parent = context["previous"]
    anchor = np.asarray(parent["action"])
    goal = np.asarray(context["goal"], dtype=np.float32)
    env = environment(context["physics"])
    obs = observation(goal, parent, "A")
    actor, critic = selected()
    noise = stable_seed(70382, index)
    rng = np.random.default_rng(noise)
    shared_noise = rng.normal(0, .45, (BUDGET, len(LIMITS)))
    absolute = ABSOLUTE / f"cfm/seed{SEED}/epoch522.pt"
    proposed = {
        METHODS[0]: anchor + LIMITS * rng.uniform(-1, 1, shared_noise.shape),
        METHODS[1]: anchor + LIMITS * np.clip(shared_noise, -1, 1),
        METHODS[2]: actions(actor, obs, anchor, noise, BUDGET),
        METHODS[3]: actions(SUCCESS / f"cfm/seed{SEED}/epoch522.pt", obs, anchor, noise, BUDGET),
        METHODS[4]: actions(absolute, obs, anchor, noise, BUDGET),
        METHODS[5]: actions(absolute, obs, anchor, noise, BUDGET, bounded=False),
    }
    bank = {key: action_trials(env, goal, seq) for key, seq in proposed.items()}
    cma = local_bank(env, "ordinary", goal, anchor, stable_seed(70383, index), budget=BUDGET, trace=True)
    bank[METHODS[6]] = cma["records"]
    results = {}
    for name, trials in bank.items():
        delta = np.asarray([r["action"] for r in trials]) - anchor
        assert np.allclose(anchor + delta, [r["action"] for r in trials], rtol=0, atol=1e-12)
        gains, probs = critic_scores(critic, obs, delta)
        results[name] = [{**render_trial(row), "predicted_gain_m": float(gain), "predicted_hit": float(prob)}
                         for row, gain, prob in zip(trials, gains, probs)]
    return {"id": index, "banks": results}


def metrics(trials, context, name, low, high):
    anchor = np.asarray(context["previous"]["action"])
    deltas = np.asarray([t["action"] for t in trials]) - anchor
    box = (np.abs(deltas) > LIMITS + 1e-8).any(axis=1)
    empirical = ((deltas < low - 1e-8) | (deltas > high + 1e-8)).any(axis=1)
    executed = np.array([r["executed"] for r in trials], dtype=bool)
    valid = np.array([r["valid"] for r in trials], dtype=bool)
    obs = [r for r in trials if r["valid"]]
    base = context["previous"]["cost"]
    out = {"id": context["id"], "attempts": len(trials), "executions": sum(t["executed"] for t in trials),
           "valid": len(obs), "out": int(box.sum()), "valid_out": int(box[valid].sum()),
           "empirical_out": int(empirical.sum()), "random_hit": False, "random_hit_expected": 0.,
           "critic_hit": False, "oracle_hit": False}
    eligible = np.flatnonzero(executed)
    if not len(eligible):
        return out
    choice = max(eligible, key=lambda i: trials[i]["predicted_gain_m"])
    rng = np.random.default_rng(stable_seed(70384, context["id"], METHODS.index(name)))
    out.update(random_hit=bool(trials[rng.choice(eligible)].get("success", False)),
               random_hit_expected=float(np.mean([trials[i].get("success", False) for i in eligible])),
               critic_hit=bool(trials[choice].get("success", False)),
               critic_selected_out=bool(box[choice]), critic_selected_valid=bool(valid[choice]))
    if not obs:
        return out
    actual = base - np.array([r["cost"] for r in obs])
    predicted = np.array([r["predicted_gain_m"] for r in obs])
    hit = np.array([r["success"] for r in obs])
    best = int(actual.argmax())
    rho = None
    if len(obs) >= 2 and np.ptp(actual) > 0 and np.ptp(predicted) > 0:
        rho = float(spearmanr(actual, predicted).statistic)
    risk = abs(predicted - actual)
    out.update(oracle_hit=bool(hit[best]), oracle_gain_m=float(actual[best]), spearman=rho,
               errors_m=risk.tolist(), errors_out_m=risk[box[valid]].tolist(),
               errors_in_m=risk[~box[valid]].tolist())
    if valid[choice]:
        chosen_gain = base - trials[choice]["cost"]
        out.update(critic_gain_m=chosen_gain, regret_m=float(actual[best] - chosen_gain),
                   critic_beats_random=float(((actual < chosen_gain - 1e-10).sum() + len(eligible) - len(obs))
                                             / len(eligible)))
    else:
        out["critic_beats_random"] = 0.
    return out


def summarize(rows):
    summary = {}
    for name in METHODS:
        cases = rows[name]
        counts = ("attempts", "executions", "valid", "out", "valid_out", "empirical_out",
                  "random_hit", "critic_hit", "oracle_hit", "critic_selected_out", "critic_selected_valid")
        result = {key: sum(row.get(key, 0) for row in cases) for key in counts}
        for key in ("random_hit_expected", "critic_gain_m", "oracle_gain_m", "regret_m", "spearman",
                    "critic_beats_random"):
            sample = [r[key] for r in cases if r.get(key) is not None]
            result[key] = float(np.mean(sample)) if sample else None
        for key in ("errors_m", "errors_out_m", "errors_in_m"):
            sample = [value for r in cases for value in r.get(key, [])]
            result[f"mae_{key[7:]}"] = float(np.mean(sample)) if sample else None
        summary[name] = result
    reference = METHODS[1]
    return {"methods": summary, "oracle_vs_gaussian": {
        name: hit_interval([r["oracle_hit"] for r in rows[name]], [r["oracle_hit"] for r in rows[reference]])
        for name in METHODS if name != reference}}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    folder = args.out / "phase1"
    path = folder / "contexts.json.gz"
    bank_path = folder / "replay.json.gz"
    if not bank_path.exists():
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            contexts = read(path) if path.exists() else collect_contexts(pool)
            if not path.exists():
                write(path, contexts)
            banks = []
            for index, row in enumerate(pool.map(trial_bank, contexts, chunksize=1), start=1):
                banks.append(row)
                if index % 10 == 0:
                    print(f"Phase 1 full replay {index}/100", flush=True)
        write(bank_path, banks)
    else:
        contexts, banks = read(path), read(bank_path)
    with h5py.File(MIXED / "expanded_bank.h5") as file:
        train = file["train/candidates"]
        deltas = train["candidate_delta"][:][train["valid"][:]]
    low, high = deltas.min(axis=0), deltas.max(axis=0)
    rows = {name: [metrics(bank["banks"][name], state, name, low, high)
                  for state, bank in zip(contexts, banks, strict=True)] for name in METHODS}
    aggregate = summarize(rows)
    write(folder / "metrics.json", {**aggregate, "by_context": rows})
    print(aggregate, flush=True)


if __name__ == "__main__":
    main()
