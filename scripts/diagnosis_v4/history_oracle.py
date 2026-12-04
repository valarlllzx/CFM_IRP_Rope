"""Audit three generators by executing each compliant candidate on identical histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import feasible_indices, hit_interval, read, stable_seed, write
from scripts.diagnosis_v3.control import gaussian_moves
from scripts.diagnosis_v4.history_cfm import cfm_moves
from scripts.diagnosis_v4.history_data import OUT, TEST_PHYSICS, rope, throw
from scripts.diagnosis_v4.history_eval import make_scorer


NAMES = ("gaussian", "last", "history")


def prefix(route):
    history = []
    for bundle in route["rounds"]:
        trial = bundle["anchor"]
        if not trial["valid"] or trial["success"]:
            break
        history.append(trial)
    return history


def candidates_for(job):
    out, state, history, mode = job
    goal = np.asarray(state["goal"])
    env = rope(state["physics"])
    score = make_scorer(out, mode, history, goal)
    seed = stable_seed(7231, state["id"])
    anchor = np.asarray(history[-1]["action"])
    result = {}
    for name in NAMES:
        moves = (gaussian_moves(anchor, seed, 16) if name == "gaussian"
                 else cfm_moves(out, name, goal, history, seed, 16))
        planned = moves[feasible_indices(env, moves)]
        costs = score(planned) if len(planned) else np.empty(0)
        picked = int(costs.argmin()) if len(costs) else None
        observations = []
        for index, action in enumerate(planned):
            trial = throw(env, goal, action)
            observations.append({"action": action.tolist(), "score": float(costs[index]), "cost": trial.get("cost"),
                                 "hit": trial.get("success", False), "picked": index == picked,
                                 "valid": trial["valid"], "executed": trial["executed"]})
        result[name] = observations
    return {"id": state["id"], "physics": state["physics"], "depth": len(history), "methods": result}


def summarize(rows):
    out = {}
    for physics in TEST_PHYSICS:
        states = [row for row in rows if row["physics"] == physics]
        stats, events = {}, {}
        for name in NAMES:
            trials = [row["methods"][name] for row in states]
            events[name] = [any(r["hit"] for r in candidates) for candidates in trials]
            stats[name] = {"cases": len(states), "oracle": sum(events[name]),
                           "selected_hits": sum(any(r["hit"] and r["picked"] for r in rs) for rs in trials),
                           "valid": sum(r["valid"] for rs in trials for r in rs)}
        out[physics] = {"methods": stats,
                        "history_vs_gaussian": hit_interval(events["history"], events["gaussian"]),
                        "history_vs_last": hit_interval(events["history"], events["last"])}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out = args.out
    path = out / "cfm_oracle_replays.json.gz"
    if path.exists():
        rows = read(path)
    else:
        scorer = read(out / "dynamics_accuracy.json")["selected"]
        data = [row for row in read(out / "dynamics_data.json.gz") if row["split"] == "test"]
        tasks = []
        for physics in TEST_PHYSICS:
            candidates = [(r, prefix(r)) for r in data if r["physics"] == physics]
            tasks.extend((out, row, history, scorer) for row, history in candidates if len(history) > 1)
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, row in enumerate(pool.map(candidates_for, tasks, chunksize=1), 1):
                rows.append(row)
                if count % 15 == 0:
                    print(f"CFM full candidate oracle {count}/{len(tasks)}", flush=True)
        write(path, rows)
    summary = summarize(rows)
    write(out / "cfm_oracle_summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
