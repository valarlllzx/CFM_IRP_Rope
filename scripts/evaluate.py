"""Evaluate policies with equal simulation budgets and paired held-out goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import binomtest
import torch

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from models.policy import load_policy
from envs.trajectory import goal_error, resample
from scripts.solve import solve


_MODELS = {}
_ENVS = {}
_TRAIN = {}
_DATA = {}
METHODS = ("random", "mlp", "initial", "resampling", "mlp_refine", "refine",
           "ablate_goal", "ablate_previous", "ablate_error")


def _start():
    global _TRAIN, _DATA
    torch.set_num_threads(1)
    _TRAIN = config("train")
    _DATA = config("dataset")


def _env(name):
    if name not in _ENVS:
        _ENVS[name] = RopeEnv(RopeScales(*_DATA["test_physics"][name]))
    return _ENVS[name]


def _model(directory, name):
    key = (directory, name)
    if key not in _MODELS:
        _MODELS[key] = load_policy(Path(directory) / name / "checkpoint.pt")
    return _MODELS[key]


def _worker(task):
    directory, seed, name, index, goal, methods, shuffle = task
    env = _env(name)
    action_seed = int(np.random.SeedSequence([seed, index, 128]).generate_state(1)[0])
    histories = {}
    cache = {}
    for method in methods:
        initial = None if method == "random" else _model(directory, "mlp" if method == "mlp" else "initial")
        refinement = _model(directory, "refine" if method == "shuffled" else method) if method in {
            "mlp_refine", "refine", "ablate_goal", "ablate_previous", "ablate_error", "shuffled"} else None
        histories[method] = solve(env, goal, initial, refinement,
                                  trials=1 if method in ("random", "mlp", "initial") else _TRAIN["max_trials"],
                                  seed=action_seed, steps=_TRAIN["euler_steps"],
                                  proposals=_TRAIN["max_proposals"], threshold=_DATA["threshold"],
                                  shuffle=shuffle if method == "shuffled" else None, cache=cache)
    return {"seed": seed, "physics": name, "goal_id": index, "goal": goal, "methods": histories}


def _shuffle_sources(rows, threshold, trials):
    """Derange trajectories within physics, using the same trial where available."""
    donors = []
    for trial in range(trials - 1):
        eligible = []
        for row in rows:
            history = row["methods"]["refine"]
            if len(history) > trial and history[trial]["error"] is not None and history[trial]["error"] > threshold:
                entry = history[trial]
                eligible.append((row["goal_id"], entry["action"][3], entry["trajectory"]))
        donors.append(sorted(eligible, key=lambda entry: entry[1]))
    shuffled = [dict() for _ in rows]
    for trial, entries in enumerate(donors):
        selected = {entry[0]: entries[(i + 1) % len(entries)][2]
                    for i, entry in enumerate(entries)} if len(entries) > 1 else {}
        for row, mapping in zip(rows, shuffled):
            goal_id = row["goal_id"]
            if goal_id in selected:
                mapping[trial] = selected[goal_id]
            else:
                for donor, _, path in entries + donors[0]:
                    if donor != goal_id:
                        mapping[trial] = path
                        break
    return shuffled


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(histories, limit, threshold):
    first_hit = []
    current, best, improvement = [], [], []
    proposals, valid, executed, failed = 0, 0, 0, 0
    generation, selection = [], []
    for history in histories:
        errors = [row["error"] for row in history]
        first_hit.append(next((i + 1 for i, error in enumerate(errors)
                               if error is not None and error <= threshold), limit + 1))
        running = float("inf")
        best_errors = []
        for index in range(limit):
            if index < len(errors) and errors[index] is not None:
                running = min(running, errors[index])
            best_errors.append(running if np.isfinite(running) else np.nan)
        best.append(best_errors)
        current.append([np.nan if value is None else value for value in errors] +
                       [np.nan] * (limit - len(errors)))
        improvement.extend(after < before for before, after in zip(errors, errors[1:])
                           if before is not None and after is not None)
        for row in history:
            generation.append(row["generation_seconds"])
            selection.append(row["selection_seconds"])
            proposals += row["proposals"]
            valid += row["valid_proposals"]
            executed += row["executed"]
            failed += row["executed"] and row["error"] is None
    hits = np.array(first_hit)
    best = np.asarray(best).T
    return {"tasks": len(histories), "SR": [float(np.mean(hits <= n)) for n in range(1, limit + 1)],
            "mean_error_m": [_mean(column[np.isfinite(column)]) for column in np.array(current).T],
            "mean_best_error_m": [_mean(column[np.isfinite(column)]) for column in best],
            "error_coverage": [int(np.isfinite(column).sum()) for column in best],
            "mean_trials_to_success": _mean(hits[hits <= limit]),
            "improvement_rate": _mean(improvement), "improvement_pairs": len(improvement),
            "valid_action_rate": valid / proposals, "proposals": proposals,
            "mean_generation_ms": 1000 * _mean(generation), "mean_selection_ms": 1000 * _mean(selection),
            "executions": executed, "simulation_failures": failed}


def _best(history):
    return min((row["error"] for row in history if row["error"] is not None), default=np.inf)


def paired(rows, threshold, candidate="refine", baseline="resampling"):
    counts, errors = {}, {}
    win = loss = 0
    for row in rows:
        a = _best(row["methods"][candidate])
        b = _best(row["methods"][baseline])
        effect = int(a <= threshold) - int(b <= threshold)
        counts.setdefault(row["goal_id"], []).append(effect)
        if np.isfinite(a) and np.isfinite(b):
            errors.setdefault(row["goal_id"], []).append(a - b)
        win += effect == 1
        loss += effect == -1
    def interval(values):
        if not values:
            return None
        effects = np.array([np.mean(group) for group in values.values()])
        rng = np.random.default_rng(901)
        bootstrap = rng.choice(effects, size=(5000, len(effects)), replace=True).mean(axis=1)
        return {"estimate": float(effects.mean()), "ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}
    key = "sr1_delta" if candidate == "initial" else "sr5_delta"
    result = {key: interval(counts), "best_error_delta_m": interval(errors),
              "rows": len(rows), f"{candidate}_only_success": win, f"{baseline}_only_success": loss}
    if len(rows) == len(counts):
        result["exact_mcnemar_p"] = float(binomtest(win, win + loss, 0.5).pvalue) if win + loss else 1.0
    return result


def multimodal(directory, seed, goals, count):
    rows = []
    env = _env("A")
    model = _model(directory, "initial")
    for index, goal in enumerate(goals):
        generator = torch.Generator().manual_seed(seed + 2200 + index)
        start = perf_counter()
        actions = model.propose({"goal": goal}, generator, _TRAIN["euler_steps"], count)
        elapsed = perf_counter() - start
        successes, joints, errors = [], [], []
        valid, simulations = 0, 0
        for action in actions:
            env.reset(goal)
            result = env.execute(action, record_full=False)
            valid += result["valid"] or result["executed"]
            simulations += result["executed"]
            if not result["valid"]:
                errors.append(None)
                continue
            error, _ = goal_error(result["tip_trajectory"], goal)
            errors.append(error)
            if error <= _DATA["threshold"]:
                successes.append(action)
                joints.append(resample(result["times"], result["joint_trajectory"][:, :3]))
        def pairwise(values, axis):
            if len(values) < 2:
                return None
            values = np.asarray(values)
            a, b = np.triu_indices(len(values), 1)
            return float(np.sqrt(np.mean(np.square(values[a] - values[b]), axis=axis)).mean())
        success_actions = np.asarray(successes).reshape(-1, 12)
        rows.append({"goal": goal, "proposals": count, "valid": valid, "executions": simulations,
                     "successes": len(successes), "success_rate": len(successes) / count,
                     "mean_batch_generation_ms_per_action": 1000 * elapsed / count,
                     "waypoint_pairwise_rms_rad": pairwise(success_actions[:, :9], 1),
                     "duration_pairwise_rms_s": pairwise(success_actions[:, 9:], 1),
                     "joint_path_pairwise_rms_rad": pairwise(joints, (1, 2)),
                     "successful_swing_directions": np.unique(np.sign(success_actions[:, 3])).tolist(),
                     "successful_actions": successes, "errors_m": errors})
    return rows


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def checkpoint_digest(directory, methods, goals):
    digest = hashlib.sha256(goals.tobytes())
    for path in (Path(__file__), Path(__file__).with_name("solve.py"),
                 Path(__file__).resolve().parents[1] / "envs/rope_env.py"):
        digest.update(path.read_bytes())
    digest.update(json.dumps([_TRAIN, _DATA, config("env"), config("action")], sort_keys=True).encode())
    for name in ("initial", "mlp", "refine", "mlp_refine", *methods[6:]):
        path = Path(directory) / name / "checkpoint.pt"
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path("data/workspace.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--seeds", type=int, nargs="+", default=config("train")["seeds"])
    parser.add_argument("--physics", nargs="+", default=list(config("dataset")["test_physics"]))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--goals", type=int, default=100)
    parser.add_argument("--multimodal-goals", type=int, default=5)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--ablation-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--ablation-physics", nargs="+", default=["A"])
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.goals <= 0 or args.workers <= 0:
        parser.error("expected positive goals and workers")
    if args.model_dir and len(args.seeds) != 1:
        parser.error("--model-dir requires a single --seeds value")
    with np.load(args.workspace) as workspace:
        goals = workspace["goals"][:args.goals]
        split = str(workspace["split"]) if "split" in workspace else "test"
    if len(goals) != args.goals:
        parser.error("workspace has fewer goals than requested")
    _start()
    args.out.mkdir(parents=True, exist_ok=True)
    active = METHODS[:6] if args.no_ablation else METHODS
    all_rows = []
    report = {"threshold_m": _DATA["threshold"], "goal_count": len(goals), "split": split,
              "seeds": args.seeds, "by_seed": {}, "multimodal": {}}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start) as pool:
        for seed in args.seeds:
            directory = str(args.model_dir or args.runs / f"seed{seed}")
            report["by_seed"][seed] = {}
            for name in args.physics:
                ablate = seed in args.ablation_seeds and name in args.ablation_physics
                methods = active if ablate else active[:6]
                path = args.out / f"seed{seed}_{name}_trials.json.gz"
                signature_path = path.with_suffix(".sha256")
                signature = checkpoint_digest(directory, methods, goals)
                cached = (args.resume and path.is_file() and signature_path.is_file()
                          and signature_path.read_text(encoding="utf-8") == signature)
                if cached:
                    with gzip.open(path, "rt", encoding="utf-8") as source:
                        rows = json.load(source)
                else:
                    jobs = [(directory, seed, name, i, g, methods, None) for i, g in enumerate(goals)]
                    rows = list(pool.map(_worker, jobs, chunksize=2))
                    if len(methods) > 6:
                        shuffle = _shuffle_sources(rows, _DATA["threshold"], _TRAIN["max_trials"])
                        jobs = [(directory, seed, name, i, g, ("shuffled",), shuffle[i]) for i, g in enumerate(goals)]
                        for row, other in zip(rows, pool.map(_worker, jobs, chunksize=2)):
                            row["methods"].update(other["methods"])
                    temporary = path.with_suffix(".partial.gz")
                    with gzip.open(temporary, "wt", encoding="utf-8") as out:
                        json.dump(rows, out, default=_json, allow_nan=False, separators=(",", ":"))
                    temporary.replace(path)
                    signature_path.write_text(signature, encoding="utf-8")
                methods = list(rows[0]["methods"])
                summary = {method: summarize([row["methods"][method] for row in rows],
                                             _TRAIN["max_trials"], _DATA["threshold"]) for method in methods}
                summary["paired_refine_vs_resampling"] = paired(rows, _DATA["threshold"])
                summary["paired_initial_vs_random"] = paired(rows, _DATA["threshold"], "initial", "random")
                report["by_seed"][seed][name] = summary
                all_rows.extend({"goal_id": row["goal_id"], "physics": name,
                                 "methods": {method: [{"error": trial["error"]} for trial in row["methods"][method]]
                                             for method in ("refine", "resampling", "initial", "random")}}
                                for row in rows)
                print(f"seed {seed} {name}: "
                      f"initial {summary['initial']['SR'][0]:.0%}, "
                      f"resampling {summary['resampling']['SR'][-1]:.0%}, "
                      f"refine {summary['refine']['SR'][-1]:.0%} ({perf_counter()-start:.1f}s)", flush=True)
            if args.multimodal_goals:
                report["multimodal"][seed] = multimodal(directory, seed, goals[:args.multimodal_goals], 50)
    report["paired_by_physics"] = {name: paired([r for r in all_rows if r["physics"] == name],
                                               _DATA["threshold"]) for name in args.physics}
    report["paired_initial_vs_random_by_physics"] = {
        name: paired([r for r in all_rows if r["physics"] == name], _DATA["threshold"], "initial", "random")
        for name in args.physics}
    report["seconds"] = perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(report, default=_json, allow_nan=False, indent=2),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
