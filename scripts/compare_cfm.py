"""Compare single-shot generators and selectors on shared goals with full rollout scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from envs.trajectory import measure
from scripts.evaluate import DEFAULT_CFM, Proxy, _env, _model, _start, default_proxy, library_start
from envs.config import config
from scripts.solve import feasible


def replay(env, goal, action, threshold):
    env.reset(goal)
    result = env.execute(action, record_full=False, record_collision=False)
    return measure(result, goal, threshold)["distance_m"] if result["valid"] else None


def evaluate_goal(job):
    name, index, goal, models, proxies, seed, steps, count, threshold = job
    env = _env(name)
    rows = {}
    for path in models:
        policy = _model(path / "checkpoint.pt")
        proposed = policy.propose({"goal": goal}, torch.Generator().manual_seed(seed), steps, count)
        actions = feasible(env, proposed)
        distances = [replay(env, goal, action, threshold) for action in actions]
        measured = [d for d in distances if d is not None]
        row = {"first_valid": distances[0] if distances else None,
               "oracle": min(measured, default=None), "feasible": len(actions), "distances": distances}
        for proxy in proxies:
            selector = Proxy(proxy, env.space.action_dim, length=env.settings["length"])
            row[str(proxy)] = distances[int(selector.cost(actions, goal).argmin())] if distances else None
        rows[str(path)] = row
    return {"physics": name, "index": int(index), "goal": goal.tolist(), "models": rows,
            "library": replay(env, goal, library_start(name, goal), threshold)}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--models", type=Path, nargs="+", default=[DEFAULT_CFM])
    cli.add_argument("--proxies", type=Path, nargs="*", default=[default_proxy(DEFAULT_CFM)],
                     help="optional historical selectors; pass --proxies alone for generator metrics only")
    cli.add_argument("--physics", nargs="+", default=["A"])
    cli.add_argument("--workspace", type=Path, default=Path("data/workspace.npz"))
    cli.add_argument("--goals", type=int, default=32)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--subset-seed", type=int, default=917)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    settings = config("train")["initial_cfm"]
    threshold = config("dataset")["threshold"]
    with np.load(args.workspace) as data:
        goals = data["goals"]
    if not 1 <= args.goals <= len(goals):
        cli.error("goals must fit the workspace")
    ids = np.random.default_rng(args.subset_seed).choice(len(goals), args.goals, replace=False)
    jobs = [(name, i, goals[i], args.models, args.proxies, args.seed, settings["euler_steps"],
             settings["max_proposals"], threshold) for name in args.physics for i in ids]
    with ProcessPoolExecutor(args.workers, initializer=_start) as pool:
        rows = list(pool.map(evaluate_goal, jobs))
    summary = {}
    for name in args.physics:
        subset = [r for r in rows if r["physics"] == name]
        def hits(values):
            return sum(d is not None and d <= threshold for d in values)
        result = {"goals": len(subset), "library_hits": hits(r["library"] for r in subset)}
        for model in args.models:
            samples = [r["models"][str(model)] for r in subset]
            result[str(model)] = {key: hits(r[key] for r in samples)
                                  for key in ("first_valid", "oracle", *map(str, args.proxies))}
        summary[name] = result
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(seed=args.seed, subset_seed=args.subset_seed, threshold_m=threshold,
                  proposals=settings["max_proposals"], steps=settings["euler_steps"],
                  workspace=str(args.workspace), summary=summary, rows=rows)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
