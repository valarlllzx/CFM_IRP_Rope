"""Evaluate Part 1 (single-shot SR@1) and Part 2 (iterative SR@5) on held-out goals.

Both lines share the goal pool, physics settings and success criterion; only
the solver differs. Part 2 starts from a library nearest neighbour by
default, so it never depends on a Part 1 checkpoint.
"""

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
from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import lift_action
from models.delta_dynamics import dynamics_cost
from models.policy import DynamicsScorer, load_policy
from scripts.solve import solve_global_cfm, solve_irp_3d
from scripts.trajectory_planner import TrajectoryPlanner

_MODELS = {}
_ENVS = {}
_TRAIN = {}
_DATA = {}
_ACTIVE = 5
PART1 = ("initial", "initial_proxy", "initial_simulation")
_PLANNERS = {}
PART2 = ("library", "irp")
PART12 = ("cfm_irp",)


def _start():
    global _TRAIN, _DATA, _ACTIVE
    torch.set_num_threads(1)
    _TRAIN = config("train")
    _DATA = config("dataset")
    _ACTIVE = _TRAIN.get("active_joints", 3)


def physics_overrides(name):
    """Extra MuJoCo settings for the loaded / short-rope test conditions."""
    overrides = {"settle_limit": 8}
    if name.startswith("tip_"):
        overrides["tip_mass"] = float(name.removeprefix("tip_").removesuffix("g")) / 1000
    if name.startswith("length_"):
        overrides["length"] = config("env")["length"] * int(name.removeprefix("length_")) / 100
    return overrides


def _env(name):
    if name not in _ENVS:
        # Test configurations B-E live in test_physics, not train_physics; the
        # old lookup silently fell back to nominal A for them.
        scales = _DATA["train_physics"].get(name, _DATA["test_physics"].get(name))
        _ENVS[name] = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=_ACTIVE,
                              settings_overrides=physics_overrides(name))
    return _ENVS[name]


def _model(path):
    if path not in _MODELS:
        _MODELS[path] = load_policy(path)
    return _MODELS[path]


def local_limits(action_dim):
    irp = config("train")["irp"]
    return np.r_[[irp["local_angle_limit_rad"]] * (action_dim - 3),
                 [irp["local_duration_limit_s"]] * 3].astype(float)


_LIBRARY = {}


def library_start(name, goal):
    """Nearest **training-library** action, a training-free Part 2 initial action.

    This must never read ``data/raw/test.h5``: the evaluation goals in
    ``data/workspace.npz`` were themselves selected from that file, so
    querying it would hand Part 2 the answer on trial 0 (measured: 100/100
    evaluation goals have a support trajectory within 3 cm in test.h5).
    Training physics are used when available; a loaded/short rope falls back
    to the nominal training library and lets the iteration adapt.

    The ``RolloutIndex`` (and its KD-tree) is built once per physics setting
    and cached for the worker's lifetime.
    """
    if name not in _LIBRARY:
        with h5py.File("data/raw/train.h5") as file:
            group = file[name] if name in file else file["A"]
            _LIBRARY[name] = (RolloutIndex(group, _DATA, file.attrs["control_dt"]), group["action"][:])
    index, actions = _LIBRARY[name]
    neighbours = index.neighbors(goal, _DATA["voxel"])
    raw = actions[neighbours[0]] if len(neighbours) else actions[0]
    return lift_action(raw, _ACTIVE, config("env")["home"])


_PROXY = {}
DEFAULT_CFM = Path("runs/global_cfm_dense")


def default_proxy(directory):
    wide = directory / "proxy_traj_wide/checkpoint.pt"
    return wide if wide.is_file() else directory / "proxy/checkpoint.pt"


class Proxy:
    """Part 1 selector: predicted closest distance, no history.

    Load a scalar or trajectory checkpoint once per worker. Only the
    length-conditioned variant can use a pre-swing length measurement.
    """

    def __init__(self, path, action_dim, *, length=None, unknown_length=False):
        from models.delta_dynamics import (DistanceScorer, ForwardProxy, LegacyDistanceScorer,
                                           LengthForwardProxy, distance_cost, proxy_cost)
        if path not in _PROXY:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            kind = checkpoint.get("kind", "distance")
            if kind == "length_trajectory":
                model = LengthForwardProxy(checkpoint["action_dim"], checkpoint["width"],
                                           checkpoint["reference_length"])
            elif kind == "trajectory":
                model = ForwardProxy(checkpoint["action_dim"], checkpoint["width"])
            elif kind == "distance" and "network.0.weight" in checkpoint["weights"]:
                model = LegacyDistanceScorer(checkpoint["action_dim"], checkpoint["width"])
            else:
                model = DistanceScorer(checkpoint["action_dim"], checkpoint["width"],
                                       auxiliary=checkpoint.get("auxiliary", False))
            model.load_state_dict(checkpoint["weights"])
            _PROXY[path] = (model.eval(), distance_cost if kind == "distance" else proxy_cost,
                            kind, checkpoint.get("lengths", ()))
        self.model, self._cost, self.kind, self.fit_lengths = _PROXY[path]
        self.unknown_length = unknown_length
        self.score_name = "mean_soft_miss" if unknown_length else "predicted_cost_m"
        if unknown_length and self.kind != "length_trajectory":
            raise ValueError("--unknown-length requires a length-conditioned checkpoint")
        if self.model.action_dim != action_dim:
            raise ValueError("selector and environment action widths differ")
        if self.kind == "length_trajectory" and not unknown_length and (
                length is None or not np.isfinite(length) or length <= 0):
            raise ValueError("length-conditioned selector needs the observed rope length in metres")
        self.length = length
        self.action_dim = action_dim

    def cost(self, actions, goal, anchor_action=None, anchor_tip=None):
        if self.unknown_length:
            # Uniform training-length prior. Smooth the 3 cm hit boundary over 1 cm.
            distances = np.stack([self._cost(self.model, actions, goal, length=value)
                                  for value in (*self.fit_lengths, self.model.reference_length)])
            threshold = config("dataset")["threshold"]
            return torch.sigmoid(torch.from_numpy(distances - threshold) / 0.01).mean(0).numpy()
        if self.kind == "length_trajectory":
            return self._cost(self.model, actions, goal, length=self.length)
        return self._cost(self.model, actions, goal)


def _worker(task):
    directory, seed, name, index, goal, dynamics_path, proxy_path, methods, unknown_length, planning_physics = task
    env = _env(name)
    histories = {}
    reset_tip = env.get_observation()["tip"]
    selector_options = {"unknown_length": True} if unknown_length else {"length": env.settings["length"]}
    if any(m in methods for m in PART1 + PART12):
        policy = _model(Path(directory) / "checkpoint.pt")
        options = {}
        if "initial_proxy" in methods or ("cfm_irp" in methods and proxy_path):
            options["proxy"] = Proxy(proxy_path, env.space.action_dim, **selector_options)
        elif "initial_simulation" in methods or "cfm_irp" in methods:
            key = name if planning_physics == "matched" else "nominal"
            if key not in _PLANNERS:
                _PLANNERS[key] = TrajectoryPlanner.from_env(env, matched=planning_physics == "matched")
            options["planner"] = _PLANNERS[key]
        for method in PART1:
            if method not in methods:
                continue
            histories[method] = solve_global_cfm(
                env, goal, policy, seed=seed, steps=_TRAIN["initial_cfm"]["euler_steps"],
                proposals=_TRAIN["initial_cfm"]["max_proposals"], threshold=_DATA["threshold"],
                reset_tip=reset_tip, **({"first_valid": True} if method == "initial" else options))
    if "library" in methods or "irp" in methods or "cfm_irp" in methods:
        dynamics = DynamicsScorer.load(dynamics_path, local_limits(env.space.action_dim))
        if "library" in methods or "irp" in methods:
            start = library_start(name, goal)
            if "library" in methods:
                histories["library"] = solve_irp_3d(env, goal, dynamics, initial_action=start, trials=1,
                                                    seed=seed, threshold=_DATA["threshold"],
                                                    config=_TRAIN["irp"])
            if "irp" in methods:
                histories["irp"] = solve_irp_3d(env, goal, dynamics, initial_action=start,
                                                trials=_TRAIN["irp"]["max_trials"], seed=seed,
                                                threshold=_DATA["threshold"], config=_TRAIN["irp"])
        if "cfm_irp" in methods:
            selected = solve_global_cfm(
                env, goal, _model(Path(directory) / "checkpoint.pt"), seed=seed,
                steps=_TRAIN["initial_cfm"]["euler_steps"],
                proposals=_TRAIN["initial_cfm"]["max_proposals"], threshold=_DATA["threshold"],
                reset_tip=reset_tip, execute=False, **options)
            if selected[0]["action"] is None:
                histories["cfm_irp"] = selected
            else:
                histories["cfm_irp"] = solve_irp_3d(
                    env, goal, dynamics, initial_action=selected[0]["action"],
                    trials=_TRAIN["irp"]["max_trials"], seed=seed, threshold=_DATA["threshold"],
                    config=_TRAIN["irp"])
                histories["cfm_irp"][0]["planning_rollouts"] = selected[0]["planning_rollouts"]
    return {"seed": seed, "physics": name, "goal_id": index, "goal": goal.tolist(), "methods": histories}


def _json(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--model-dir", type=Path, help="Part 1 checkpoint folder (default global_cfm_dense under --runs)")
    parser.add_argument("--dynamics", type=Path, default=Path("runs/irp_3d/checkpoint.pt"))
    parser.add_argument("--proxy", type=Path, help="run the historical learned-proxy comparison")
    parser.add_argument("--planning-physics", choices=("nominal", "matched"), default="nominal",
                        help="nominal planning rope or an exact copy of execution physics")
    parser.add_argument("--first-valid-baseline", action="store_true", help="evaluate an independent first-valid swing")
    parser.add_argument("--unknown-length", action="store_true", help="average soft misses across training lengths")
    parser.add_argument("--workspace", type=Path, default=Path("data/workspace.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--physics", nargs="+", default=["A", "tip_2g", "length_090"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--goals", type=int, default=100)
    parser.add_argument("--parts", nargs="+", choices=("1", "2", "12"), default=["1", "2"])
    args = parser.parse_args()
    _start()
    with np.load(args.workspace) as workspace:
        goals = workspace["goals"][:args.goals]
    if args.goals < 1 or len(goals) != args.goals:
        parser.error("goals must be positive and fit the workspace")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.unknown_length and not args.proxy:
        parser.error("--unknown-length requires an explicit learned --proxy")
    if args.proxy and args.planning_physics == "matched":
        parser.error("--planning-physics applies to simulation planning")
    part1 = ["initial", "initial_proxy"] if args.proxy else ["initial_simulation"]
    if args.first_valid_baseline and "initial" not in part1:
        part1.append("initial")
    methods = ((part1 if "1" in args.parts else []) + (list(PART2) if "2" in args.parts else [])
               + (list(PART12) if "12" in args.parts else []))
    model_dir = args.model_dir or args.runs / DEFAULT_CFM.name
    if any(m in methods for m in PART1 + PART12):
        if not (model_dir / "checkpoint.pt").is_file():
            methods = [method for method in methods if method not in PART1 + PART12]
            print(f"skipping Part 1: no checkpoint at {model_dir}", flush=True)
    if args.proxy and not args.proxy.is_file():
        methods = [method for method in methods if method not in ("initial_proxy", "cfm_irp")]
        print(f"skipping proxy selection: no proxy at {args.proxy}", flush=True)
    if "library" in methods or "irp" in methods or "cfm_irp" in methods:
        if not args.dynamics.is_file():
            methods = [method for method in methods if method not in PART2 + PART12]
    uses_planner = "initial_simulation" in methods or ("cfm_irp" in methods and not args.proxy)
    report = {"threshold_m": _DATA["threshold"], "goals": len(goals), "methods": methods,
              "physics": args.physics, "seed": args.seed, "model_dir": str(model_dir),
              "proxy": str(args.proxy) if args.proxy else None, "unknown_length": args.unknown_length,
              "planning_physics": args.planning_physics if uses_planner else None,
              "planning_cost": _TRAIN["initial_cfm"]["planning"] if uses_planner else None, "by_physics": {}}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start) as pool:
        for name in args.physics:
            jobs = [(str(model_dir), args.seed, name, i, goal, str(args.dynamics), args.proxy,
                     methods, args.unknown_length, args.planning_physics)
                    for i, goal in enumerate(goals)]
            rows = list(pool.map(_worker, jobs, chunksize=2))
            summary = {}
            for method in methods:
                present = [r["methods"][method] for r in rows if method in r["methods"]]
                best = [min(errors) for trial in present
                        if (errors := [row["error"] for row in trial if row.get("error") is not None])]
                summary[method] = {
                    "sr1": float(np.mean([trial[0].get("success", False) for trial in present])),
                    "sr5": float(np.mean([any(row.get("success", False) for row in trial) for trial in present])),
                    "mean_best_cm": 100 * float(np.mean(best)) if best else None,
                }
                if method in PART1:
                    summary[method]["planning_rollouts"] = sum(t[0]["planning_rollouts"] for t in present)
                    summary[method]["executions"] = sum(bool(t[0]["executed"]) for t in present)
            report["by_physics"][name] = summary
            print(name, {m: (summary[m]["sr1"] if m in PART1 else summary[m]["sr5"]) for m in methods}, flush=True)
            path = args.out / f"{name}_trials.json.gz"
            with gzip.open(path.with_suffix(".partial.gz"), "wt", encoding="utf-8") as file:
                json.dump(rows, file, default=_json, allow_nan=False, separators=(",", ":"))
            path.with_suffix(".partial.gz").replace(path)
    report["seconds"] = perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
