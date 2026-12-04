"""Paired one-factor-at-a-time sensitivity using held-out nominal actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from dataclasses import asdict
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

from datasets.build_workspace import RolloutIndex
from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.diagnosis.common import OUT, THRESHOLD, quantiles, write


FACTORS = {
    "mass": [0.25, 0.5, 1, 2, 4],
    "bend": [0.1, 0.3, 1, 3, 10],
    "twist": [0.1, 0.3, 1, 3, 10],
    "damping": [0.1, 0.3, 1, 3, 10],
    "length": [0.8, 0.9, 1, 1.1, 1.2],
    "tip_g": [0, 2, 5, 10],
}


def compiled(env):
    library = Path(mj.__file__).parent
    candidates = list(library.glob("mujoco.dll")) + list(library.glob("libmujoco.so.*"))
    get_config = ctypes.CDLL(str(candidates[0])).mj_getPluginConfig
    get_config.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p)
    get_config.restype = ctypes.c_char_p
    model = env.model
    plugin = int(model.body_plugin[env.body_ids[-1]])
    stiffness = {key: float(get_config(model._address, plugin, key.encode())) for key in ("bend", "twist")}
    cable_dofs = np.isin(model.dof_bodyid, env.body_ids)
    mass = model.body_mass[env.body_ids]
    path = env.get_observation()["rope"]
    return dict(stiffness, mass_kg=float(mass.sum()),
                tip_added_kg=float(mass[-1] - mass[0]),
                damping=float(np.median(model.dof_damping[cable_dofs])),
                length_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                initial_tip_m=path[-1].tolist(), settle_s=env.settled_time,
                settle_max_speed=env.settled_speed)


def simulate(job):
    name, settings, actions, goals, own_goals = job
    scale = RopeScales(**{key: settings[key] for key in asdict(RopeScales()) if key in settings})
    defaults = config("env")
    requested = {"length": defaults["length"] * settings.get("length", 1),
                 "tip_mass": settings.get("tip_g", 0) / 1000, "settle_limit": 8}
    try:
        env = RopeEnv(scale, settings_overrides=requested)
    except (RuntimeError, ValueError) as error:
        return name, {"initialization_error": str(error)}, None
    model = compiled(env)
    expected = np.array([defaults["mass"] * scale.mass + requested["tip_mass"], requested["tip_mass"],
                         defaults["damping"] * scale.damping, requested["length"],
                         defaults["bend"] * scale.bend, defaults["twist"] * scale.twist])
    actual = [model[key] for key in ("mass_kg", "tip_added_kg", "damping", "length_m", "bend", "twist")]
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    paths = np.full((len(actions), 64, 3), np.nan)
    errors = np.full((len(actions), len(goals)), np.nan)
    own_errors = np.full(len(actions), np.nan)
    collision = np.zeros((len(actions), 3), dtype=bool)
    for i, action in enumerate(actions):
        env.reset()
        trial = env.execute(action, record_full=False)
        if trial["valid"]:
            tree = cKDTree(trial["tip_trajectory"])
            paths[i] = trial["tip64"]
            errors[i] = tree.query(goals)[0]
            own_errors[i] = tree.query(own_goals[i])[0]
            collision[i] = trial["collision"]
    return name, model, dict(paths=paths, errors=errors, own_errors=own_errors, collision=collision)


def compare(base, variant):
    good = np.isfinite(variant["own_errors"])
    paired = good & np.isfinite(base["own_errors"])
    b, v = base["errors"][paired], variant["errors"][paired]
    before, after = b <= THRESHOLD, v <= THRESHOLD
    rms = np.sqrt(np.mean(np.sum((base["paths"][paired] - variant["paths"][paired]) ** 2, axis=2), axis=1))
    own_before, own_after = base["own_errors"][paired], variant["own_errors"][paired]
    return {"attempts": len(good), "valid": int(good.sum()), "paired": int(paired.sum()),
            "trajectory_rms_m": quantiles(rms), "abs_goal_error_change_m": quantiles(np.abs(v - b)),
            "own_goal_error_m": quantiles(own_after), "own_goal_base_hits": int((own_before <= THRESHOLD).sum()),
            "own_goal_lost": int(((own_before <= THRESHOLD) & (own_after > THRESHOLD)).sum()),
            "base_hits": int(before.sum()), "base_misses": int((~before).sum()),
            "lost": int((before & ~after).sum()), "gained": int((~before & after).sum()),
            "reachable_goals": int(after.any(axis=0).sum()),
            "collision_counts": variant["collision"][good].sum(axis=0).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    settings = config("dataset")
    rng = np.random.default_rng(450813)
    with np.load("data/workspace.npz") as file:
        goals = file["goals"]
    with h5py.File("data/raw/test.h5") as file:
        index = RolloutIndex(file["A"], settings, file.attrs["control_dt"])
    eligible = np.where(index.dynamic.any(axis=1))[0]
    selected = rng.choice(eligible, args.count, replace=False)
    chosen = index.actions[selected]
    own_goals = np.array([index.tip[i, rng.choice(np.flatnonzero(index.dynamic[i]))] for i in selected])
    scenarios = {"A": {}}
    for factor, levels in FACTORS.items():
        for value in levels:
            if value != (0 if factor == "tip_g" else 1):
                scenarios[f"{factor}_{value:g}"] = {factor: value}
    for name, values in settings["test_physics"].items():
        if name != "A":
            scenarios[name] = asdict(RopeScales(*values))
    jobs = [(name, change, chosen, goals, own_goals) for name, change in scenarios.items()]
    results = {}
    arrays = {"action_ids": selected, "actions": chosen, "goals": goals, "own_goals": own_goals}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, verification, trajectory in pool.map(simulate, jobs):
            if name == "A":
                base = trajectory
                assert base is not None
            row = {"parameters": scenarios[name], "compiled": verification}
            if trajectory is not None:
                row.update(compare(base, trajectory))
                arrays.update({f"{name}_{k}": values for k, values in trajectory.items()})
            results[name] = row
            print(name, row.get("valid"), row.get("trajectory_rms_m"), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "physics_raw.npz", **arrays)
    write("physics", results)


if __name__ == "__main__":
    main()
