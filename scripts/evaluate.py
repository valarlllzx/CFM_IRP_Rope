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
from models.delta_dynamics import dynamics_cost
from models.policy import DynamicsScorer, load_policy
from scripts.solve import solve_global_cfm, solve_irp_3d

_MODELS = {}
_ENVS = {}
_TRAIN = {}
_DATA = {}
PART1 = ("initial", "initial_proxy")
PART2 = ("library", "irp")


def _start():
    global _TRAIN, _DATA
    torch.set_num_threads(1)
    _TRAIN = config("train")
    _DATA = config("dataset")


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
        scales = _DATA["train_physics"].get(name)
        _ENVS[name] = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=3,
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
    return actions[neighbours[0]] if len(neighbours) else actions[0]


_PROXY = {}


class Proxy:
    """Part 1 selector: predicted closest distance, no history.

    Loads the ``DistanceScorer`` trained by ``scripts.train_proxy``. It sees
    only (action, goal), so selecting with it keeps Part 1 single-shot.
    Cached per checkpoint so a worker loads it once, not once per goal.
    """

    def __init__(self, path, action_dim):
        from models.delta_dynamics import DistanceScorer, distance_cost
        if path not in _PROXY:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            model = DistanceScorer(checkpoint["action_dim"], checkpoint["width"])
            model.load_state_dict(checkpoint["weights"])
            _PROXY[path] = model.eval()
        self.model = _PROXY[path]
        self.action_dim = action_dim
        self._cost = distance_cost

    def cost(self, actions, goal, anchor_action=None, anchor_tip=None):
        return self._cost(self.model, actions, goal)


def _worker(task):
    directory, seed, name, index, goal, dynamics_path, proxy_path, methods = task
    env = _env(name)
    histories = {}
    reset_tip = env.get_observation()["tip"]
    if "initial" in methods or "initial_proxy" in methods:
        policy = _model(Path(directory) / "checkpoint.pt")
        for method in ("initial", "initial_proxy"):
            if method not in methods:
                continue
            proxy = Proxy(proxy_path, env.space.action_dim) if method == "initial_proxy" else None
            histories[method] = solve_global_cfm(
                env, goal, policy, seed=seed, steps=_TRAIN["initial_cfm"]["euler_steps"],
                proposals=_TRAIN["initial_cfm"]["max_proposals"], threshold=_DATA["threshold"],
                proxy=proxy, reset_tip=reset_tip)
    if "library" in methods or "irp" in methods:
        start = library_start(name, goal)
        dynamics = DynamicsScorer.load(dynamics_path, local_limits(len(start)))
        if "library" in methods:
            histories["library"] = solve_irp_3d(env, goal, dynamics, initial_action=start, trials=1, seed=seed,
                                                threshold=_DATA["threshold"], config=_TRAIN["irp"])
        if "irp" in methods:
            histories["irp"] = solve_irp_3d(env, goal, dynamics, initial_action=start,
                                            trials=_TRAIN["irp"]["max_trials"], seed=seed,
                                            threshold=_DATA["threshold"], config=_TRAIN["irp"])
    return {"seed": seed, "physics": name, "goal_id": index, "goal": goal.tolist(), "methods": histories}


def _json(value):
    return value.tolist() if isinstance(value, np.ndarray) else value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--model-dir", type=Path, help="Part 1 folder containing checkpoint.pt (default runs/global_cfm)")
    parser.add_argument("--dynamics", type=Path, default=Path("runs/irp_3d/checkpoint.pt"))
    parser.add_argument("--proxy", type=Path, default=Path("runs/global_cfm/proxy/checkpoint.pt"))
    parser.add_argument("--workspace", type=Path, default=Path("data/workspace.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--physics", nargs="+", default=["A", "tip_2g", "length_090"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--goals", type=int, default=100)
    parser.add_argument("--parts", nargs="+", choices=("1", "2"), default=["1", "2"])
    args = parser.parse_args()
    _start()
    with np.load(args.workspace) as workspace:
        goals = workspace["goals"][:args.goals]
    if len(goals) != args.goals:
        parser.error("workspace has fewer goals than requested")
    args.out.mkdir(parents=True, exist_ok=True)
    methods = (list(PART1) if "1" in args.parts else []) + (list(PART2) if "2" in args.parts else [])
    model_dir = args.model_dir or args.runs / "global_cfm"
    if "initial" in methods or "initial_proxy" in methods:
        if not (model_dir / "checkpoint.pt").is_file():
            methods = [method for method in methods if method not in PART1]
            print(f"skipping Part 1: no checkpoint at {model_dir}", flush=True)
    if "initial_proxy" in methods and not args.proxy.is_file():
        methods = [method for method in methods if method != "initial_proxy"]
        print(f"skipping proxy selection: no proxy at {args.proxy}", flush=True)
    if "library" in methods or "irp" in methods:
        if not args.dynamics.is_file():
            methods = [method for method in methods if method not in PART2]
    report = {"threshold_m": _DATA["threshold"], "goals": len(goals), "methods": methods,
              "physics": args.physics, "by_physics": {}}
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_start) as pool:
        for name in args.physics:
            jobs = [(str(model_dir), args.seed, name, i, goal, str(args.dynamics), str(args.proxy), methods)
                    for i, goal in enumerate(goals)]
            rows = list(pool.map(_worker, jobs, chunksize=2))
            summary = {}
            for method in methods:
                present = [r["methods"][method] for r in rows if method in r["methods"]]
                summary[method] = {
                    "sr1": float(np.mean([trial[0].get("success", False) for trial in present])),
                    "sr5": float(np.mean([any(row.get("success", False) for row in trial) for trial in present])),
                    "mean_best_cm": 100 * float(np.mean([
                        min((row["error"] for row in trial if row.get("error") is not None), default=np.nan)
                        for trial in present])),
                }
            report["by_physics"][name] = summary
            print(f"{name}: " + ", ".join(f"{m} SR@5 {summary[m]['sr5']:.1%}" for m in methods), flush=True)
            path = args.out / f"{name}_trials.json.gz"
            with gzip.open(path.with_suffix(".partial.gz"), "wt", encoding="utf-8") as file:
                json.dump(rows, file, default=_json, allow_nan=False, separators=(",", ":"))
            path.with_suffix(".partial.gz").replace(path)
    report["seconds"] = perf_counter() - start
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
