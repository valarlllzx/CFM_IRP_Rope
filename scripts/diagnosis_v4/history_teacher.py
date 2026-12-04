"""Obtain better CFM labels with matched CMA and proxy-guided physical searches."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.diagnosis_v2.common import local_bank
from scripts.diagnosis_v3.common import LIMITS, feasible_indices, goal_key, goal_pool, initial_action, read, stable_seed, write
from scripts.diagnosis_v3.control import cem_search, gaussian_moves
from scripts.diagnosis_v4.history_data import OUT, TRAIN_PHYSICS, VALIDATION_PHYSICS, goals_for_test, rope, throw
from scripts.diagnosis_v4.history_eval import make_scorer


CMA_BUDGET = 32
DDN_BUDGET = 32
TRAIN_GOALS_PER_SOURCE = 50
VAL_GOALS_PER_SOURCE = 10


def histories_from_policy(out, index, goal, physics, mode, depth):
    env = rope(physics)
    action = initial_action("A", goal, stable_seed(4421, index, 1))
    history = []
    for stage in range(1, depth + 1):
        observed = throw(env, goal, action)
        if not observed["valid"] or observed["success"]:
            break
        history.append(observed)
        if stage == depth:
            break
        anchor = np.asarray(observed["action"])
        moves = gaussian_moves(anchor, stable_seed(4421, index, stage, 2), 16)
        proposed = moves[feasible_indices(env, moves)]
        if not len(proposed):
            break
        if (stage + index) % 3 == 0:
            action = proposed[0]
        else:
            scorer = make_scorer(out, mode, history, goal)
            action = proposed[int(scorer(proposed).argmin())]
    return history


def diverse(moves, scores, excluded, count):
    """Rank high-quality proposals while avoiding a tiny cluster around one proxy optimum."""
    indices = np.argsort(scores, kind="stable")
    used = set(excluded)
    selected, deferred = [], []
    for i in indices:
        action = moves[i]
        key = action.tobytes()
        if key in used:
            continue
        used.add(key)
        if all(np.linalg.norm((action - prior) / LIMITS) >= .32 for prior in selected):
            selected.append(action)
            if len(selected) == count:
                return selected
        else:
            deferred.append(action)
    return (selected + deferred)[:count]


def teacher_round(job):
    out, split, index, source, goal, physics, desired_depth, mode = job
    goal = np.asarray(goal, dtype=np.float32)
    history = histories_from_policy(out, index, goal, physics, mode, desired_depth)
    if not history:
        return None
    env = rope(physics)
    anchor = np.asarray(history[-1]["action"])
    seed = stable_seed(4424, index)
    cma = local_bank(env, "ordinary", goal, anchor, seed, budget=CMA_BUDGET, trace=True)
    candidates = [(r, "cma") for r in cma["records"]]
    scorer = make_scorer(out, mode, history, goal)
    pools, predictions = [], []

    def rank(moves):
        valid = moves[feasible_indices(env, moves)]
        scores = scorer(valid) if len(valid) else np.empty(0)
        pools.append(valid)
        predictions.append(scores)
        return valid, -scores

    proposed = gaussian_moves(anchor, stable_seed(seed, 7), 32)
    cem_search(proposed, anchor, rank, stable_seed(seed, 8), rounds=3, batch_size=96)
    excluded = {np.asarray(row["action"]).tobytes() for row, _ in candidates}
    guided = diverse(np.concatenate(pools), np.concatenate(predictions), excluded, DDN_BUDGET)
    candidates.extend((throw(env, goal, move), "guided") for move in guided)
    compact = [{**{key: r.get(key) for key in ("valid", "executed", "cost", "success", "action")}, "source": name}
               for r, name in candidates]
    return {"id": index, "split": split, "physics": physics, "source": source,
            "goal": goal.tolist(), "history": history, "candidates": compact}


def make_jobs(out, mode):
    blocked = {goal_key(goal) for _, goal in goals_for_test()}
    index = 0
    jobs = []
    for split, count, physics in (("train", TRAIN_GOALS_PER_SOURCE, TRAIN_PHYSICS),
                                  ("val", VAL_GOALS_PER_SOURCE, VALIDATION_PHYSICS)):
        for i, (source, _, goal) in enumerate(goal_pool(split, count, 4430 + index, blocked)):
            blocked.add(goal_key(goal))
            # Visit the same target under two training dynamics with different attempted histories.
            for j in range(2 if split == "train" else 1):
                env = physics[(i + j * 3) % len(physics)]
                depth = 1 + ((i // len(physics)) + i + j * 2) % 4
                jobs.append((out, split, index, source, goal, env, depth, mode))
                index += 1
    return jobs


def summaries(rows):
    output = {}
    for split in ("train", "val"):
        pool = [row for row in rows if row["split"] == split]
        cma = [trial for row in pool for trial in row["candidates"] if trial["source"] == "cma"]
        guided = [trial for row in pool for trial in row["candidates"] if trial["source"] == "guided"]
        output[split] = {"contexts": len(pool), "goals": len({goal_key(row["goal"]) for row in pool}),
                         "depth": Counter(len(row["history"]) for row in pool),
                         "cma_executed": sum(row["executed"] for row in cma),
                         "guided_executed": sum(row["executed"] for row in guided),
                         "cma_hits": sum(row["success"] is True for row in cma),
                         "guided_hits": sum(row["success"] is True for row in guided),
                         "with_cma_hit": sum(any(r["success"] for r in row["candidates"] if r["source"] == "cma") for row in pool),
                         "with_guided_hit": sum(any(r["success"] for r in row["candidates"] if r["source"] == "guided")
                                                for row in pool),
                         "with_any_hit": sum(any(r["success"] for r in row["candidates"]) for row in pool)}
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out = args.out
    mode = read(out / "dynamics_accuracy.json")["selected"]
    archive = out / "teacher_data.json.gz"
    if archive.exists():
        rows = read(archive)
    else:
        jobs = make_jobs(out, mode)
        bank = out / "teacher_shards"
        pending = [job for job in jobs if not (bank / f"{job[2]:03}.json.gz").exists()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for job, result in zip(pending, pool.map(teacher_round, pending, chunksize=1), strict=True):
                write(bank / f"{job[2]:03}.json.gz", result)
                if (job[2] + 1) % 20 == 0:
                    print(f"Teacher physical searches {job[2] + 1}/{len(jobs)}", flush=True)
        rows = [result for job in jobs if (result := read(bank / f"{job[2]:03}.json.gz")) is not None]
        write(archive, rows)
    result = summaries(rows)
    write(out / "teacher_summary.json", {"scorer": mode, "statistics": result})
    print(result, flush=True)


if __name__ == "__main__":
    main()
