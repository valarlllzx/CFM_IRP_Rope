"""Evaluate Part 1 (single-shot SR@1) on held-out 4D and 3D workspace goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from datasets.build_workspace import RolloutIndex
from envs.config import DATA_DIR, RUNS_DIR, config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import split_goal
from models.policy import load_policy
from scripts.solve import solve_global_cfm
from scripts.trajectory_planner import TrajectoryPlanner

_MODELS = {}
_ENVS = {}
_TRAIN = {}
_DATA = {}
_ACTIVE = 5
PART1 = ("initial", "initial_simulation")
_PLANNERS = {}


def _start():
    global _TRAIN, _DATA, _ACTIVE
    torch.set_num_threads(1)
    _TRAIN = config("train")
    _DATA = config("dataset")
    _ACTIVE = _TRAIN.get("active_joints", 5)


def physics_overrides(name):
    """Extra MuJoCo settings for the loaded / short-rope test conditions."""
    overrides = {"settle_limit": 8.0}
    if name.startswith("tip_"):
        overrides["tip_mass"] = float(name.removeprefix("tip_").removesuffix("g")) / 1000
    if name.startswith("length_"):
        overrides["length"] = config("env")["length"] * int(name.removeprefix("length_")) / 100
    return overrides


def _env(name):
    if name not in _ENVS:
        scales = _DATA["train_physics"].get(name, _DATA["test_physics"].get(name))
        _ENVS[name] = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=_ACTIVE,
                              settings_overrides=physics_overrides(name))
    return _ENVS[name]


def _model(path):
    if path not in _MODELS:
        _MODELS[path] = load_policy(path)
    return _MODELS[path]


_LIBRARY = {}


def library_start(name, goal):
    """Nearest training-library action, reading strictly from raw/train.h5."""
    if name not in _LIBRARY:
        with h5py.File(DATA_DIR / "raw/train.h5") as file:
            group = file[name] if name in file else file["A"]
            _LIBRARY[name] = (RolloutIndex(group, _DATA, file.attrs["control_dt"]), group["action"][:])
    index, actions = _LIBRARY[name]
    neighbours = index.neighbors(goal, _DATA["voxel"])
    return actions[neighbours[0]] if len(neighbours) else actions[0]


DEFAULT_CFM = RUNS_DIR / "global_cfm_dense"


def _worker(task):
    directory, seed, name, index, goal, methods, planning_physics, goal_mode = task
    env = _env(name)
    pos, dir_2d = split_goal(goal)
    eval_dir = dir_2d if goal_mode == "4d" else None
    histories = {}
    if any(m in methods for m in PART1):
        policy = _model(Path(directory) / "checkpoint.pt")
        options = {}
        if "initial_simulation" in methods:
            key = name if planning_physics == "matched" else "nominal"
            if key not in _PLANNERS:
                _PLANNERS[key] = TrajectoryPlanner.from_env(env, matched=planning_physics == "matched")
            options["planner"] = _PLANNERS[key]
        for method in PART1:
            if method not in methods:
                continue
            histories[method] = solve_global_cfm(
                env, pos, policy, seed=seed, steps=_TRAIN["initial_cfm"]["euler_steps"],
                proposals=_TRAIN["initial_cfm"]["max_proposals"], threshold=_DATA["threshold"],
                direction=eval_dir,
                **({"first_valid": True} if method == "initial" else options))
    return {"seed": seed, "physics": name, "goal_id": index, "goal": np.asarray(goal).tolist(),
            "goal_mode": goal_mode, "methods": histories}


def _json(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def _summarize(present, goal_mode):
    best = [min(errors) for trial in present
            if (errors := [row["error"] for row in trial if row.get("error") is not None])]
    angles = [trial[0]["angle_error_deg"] for trial in present if trial[0].get("angle_error_deg") is not None]
    speeds = [trial[0]["speed_along_m_s"] for trial in present if trial[0].get("speed_along_m_s") is not None]
    curvs = [p["curvature_m_inv"] for trial in present
             if (p := trial[0].get("planned")) and p.get("curvature_m_inv") is not None]
    sr5 = float(np.mean([trial[0].get("success", False) for trial in present]))
    sr5_pos = float(np.mean([trial[0].get("pos_success", trial[0].get("success", False)) for trial in present]))
    if goal_mode == "4d":
        sr10 = float(np.mean([
            (trial[0].get("error") is not None and trial[0]["error"] <= 0.10
             and trial[0].get("angle_error_deg", 180.0) <= 10.0
             and trial[0].get("speed_along_m_s", 0.0) >= 1.0)
            for trial in present
        ]))
    else:
        sr10 = float(np.mean([
            (trial[0].get("error") is not None and trial[0]["error"] <= 0.10)
            for trial in present
        ]))
    return {
        "sr1": sr5,
        "sr_pos_5cm": sr5_pos,
        "sr_10cm": sr10,
        "mean_best_cm": 100 * float(np.mean(best)) if best else None,
        "mean_angle_deg": float(np.mean(angles)) if angles else None,
        "mean_speed_m_s": float(np.mean(speeds)) if speeds else None,
        "mean_curvature_m_inv": float(np.mean(curvs)) if curvs else None,
        "planning_rollouts": sum(t[0]["planning_rollouts"] for t in present),
        "executions": sum(bool(t[0]["executed"]) for t in present),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=RUNS_DIR)
    parser.add_argument("--model-dir", type=Path, help="Part 1 checkpoint folder (default global_cfm_dense under --runs)")
    parser.add_argument("--planning-physics", choices=("nominal", "matched"), default="nominal")
    parser.add_argument("--goal-mode", choices=("4d", "3d"), default="4d",
                        help="4d evaluates position + arrival direction; 3d evaluates position only")
    parser.add_argument("--first-valid-baseline", action="store_true")
    parser.add_argument("--workspace", type=Path, default=DATA_DIR / "workspace.npz")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "evaluation")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--physics", nargs="+", default=["A", "tip_2g", "length_090"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--goals", type=int, default=100)
    args = parser.parse_args()
    _start()
    with np.load(args.workspace) as workspace:
        goals = workspace["goals"][:args.goals]
    if args.goals < 1 or len(goals) != args.goals:
        parser.error("goals must be positive and fit the workspace")
    args.out.mkdir(parents=True, exist_ok=True)
    methods = ["initial_simulation"]
    if args.first_valid_baseline:
        methods.append("initial")
    model_dir = args.model_dir or args.runs / DEFAULT_CFM.name
    if not (model_dir / "checkpoint.pt").is_file():
        methods = []
        print(f"skipping Part 1: no checkpoint at {model_dir}", flush=True)
    uses_planner = "initial_simulation" in methods
    report = {"threshold_m": _DATA["threshold"], "goal_mode": args.goal_mode,
              "goals": len(goals), "methods": methods, "physics": args.physics,
              "seed": args.seed, "model_dir": str(model_dir),
              "planning_physics": args.planning_physics if uses_planner else None,
              "planning_cost": _TRAIN["initial_cfm"]["planning"] if uses_planner else None,
              "by_physics": {}}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start) as pool:
        for name in args.physics:
            jobs = [(str(model_dir), args.seed, name, i, goal, methods, args.planning_physics, args.goal_mode)
                    for i, goal in enumerate(goals)]
            rows = list(pool.map(_worker, jobs, chunksize=2))
            summary = {method: _summarize([r["methods"][method] for r in rows if method in r["methods"]],
                                          args.goal_mode)
                       for method in methods}
            report["by_physics"][name] = summary
            print(name, {m: summary[m]["sr1"] for m in methods}, flush=True)
            path = args.out / f"{name}_trials.json.gz"
            with gzip.open(path.with_suffix(".partial.gz"), "wt", encoding="utf-8") as file:
                json.dump(rows, file, default=_json, allow_nan=False, separators=(",", ":"))
            path.with_suffix(".partial.gz").replace(path)
    report["seconds"] = perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
