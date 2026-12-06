"""Deterministic parallel collection. Main process is the sole HDF5 writer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from envs.config import DATA_DIR, config
from envs.rope_env import RopeEnv, RopeScales


_ENVIRONMENTS = {}
SPLITS = {"train": 0, "val": 1, "test": 2}


def _collect(task):
    values, seed, start, count, active_joints = task
    key = (values, active_joints)
    if key not in _ENVIRONMENTS:
        _ENVIRONMENTS[key] = RopeEnv(RopeScales(*values), active_joints=active_joints)
    env = _ENVIRONMENTS[key]
    observations = []
    invalid = 0
    for index in range(start, start + count):
        rng = np.random.default_rng(np.random.SeedSequence([*seed, index]))
        for _ in range(20):
            env.reset()
            trial = env.execute(env.space.sample(rng))
            if trial["valid"]:
                observations.append(trial)
                break
            invalid += 1
        else:
            raise RuntimeError(f"failed to collect rollout {index} in physics {values}")
    return observations, invalid


def _allocate(group, count, action_dim=21, *, resizable=False):
    env = config("env")
    max_frames = 1 + math.ceil((config("action")["duration"][1] + env["tail_seconds"]) / env["control_dt"])
    specs = {"action": (action_dim,), "tip_trajectory": (max_frames, 3), "tip64": (64, 3),
             "rope_trajectory": (max_frames, env["links"] + 1, 3),
             "tcp_trajectory": (max_frames, 3), "joint_trajectory": (max_frames, 6),
             "collision": (3,), "tracking_error": (), "duration": (), "frames": ()}
    for key, shape in specs.items():
        dtype = {"collision": "?", "frames": "i2"}.get(key, "f4")
        group.create_dataset(key, shape=(count, *shape), dtype=dtype, compression="lzf",
                             chunks=(min(16, count), *shape),
                             maxshape=(None, *shape) if resizable else None)


def _write(group, start, trials):
    end = start + len(trials)
    counts = np.array([len(t["times"]) for t in trials])
    group["frames"][start:end] = counts
    for key, dataset in group.items():
        if key == "frames":
            continue
        if key.endswith("_trajectory"):
            padded = np.full((len(trials), *dataset.shape[1:]), np.nan, dtype=np.float32)
            for i, (trial, count) in enumerate(zip(trials, counts)):
                padded[i, :count] = trial[key]
            dataset[start:end] = padded
        else:
            dataset[start:end] = [trial[key] for trial in trials]


def collect(out, split, per_physics, workers, physics_names=None, active_joints=None):
    settings = config("dataset")
    if active_joints is None:
        active_joints = config("train").get("active_joints", 5)
    action_dim = config("action").get("waypoints", 4) * active_joints + 1
    physics = settings["test_physics" if split == "test" else "train_physics"]
    rows = [(i, name, tuple(values)) for i, (name, values) in enumerate(physics.items())
            if physics_names is None or name in physics_names]
    if not rows or per_physics <= 0 or workers <= 0:
        raise ValueError("expected at least one known physics configuration, rollout and worker")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".partial.h5")
    start_time = perf_counter()
    with h5py.File(temporary, "w") as file, ProcessPoolExecutor(max_workers=workers) as pool:
        file.attrs.update(split=split, seed=settings["seed"], control_dt=config("env")["control_dt"],
                          active_joints=active_joints)
        for physics_id, name, values in rows:
            group = file.create_group(name)
            group.attrs["physical_params"] = values
            _allocate(group, per_physics, action_dim=action_dim)
            batch_size = 20
            tasks = [(values, (settings["seed"], SPLITS[split], physics_id), start,
                      min(batch_size, per_physics - start), active_joints)
                     for start in range(0, per_physics, batch_size)]
            invalid = 0
            for (_, _, start, _, _), (trials, rejected) in zip(tasks, pool.map(_collect, tasks)):
                invalid += rejected
                _write(group, start, trials)
            group.attrs["simulation_rejections"] = invalid
            print(f"{split} {name}: {per_physics} valid, {invalid} numerical rejects "
                  f"({perf_counter() - start_time:.1f}s cumulative)", flush=True)
    temporary.replace(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--per-physics", type=int, required=True)
    parser.add_argument("--physics", nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--active-joints", type=int, choices=(3, 5))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    collect(args.out or DATA_DIR / "raw" / f"{args.split}.h5",
            args.split, args.per_physics, args.workers, args.physics, args.active_joints)


if __name__ == "__main__":
    main()
