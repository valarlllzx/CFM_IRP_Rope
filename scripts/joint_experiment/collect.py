"""Add wrist-1 and wrist-2 variation to independently sampled parent actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from datasets.collect_rollouts import _allocate, _write
from envs.rope_env import RopeEnv, RopeScales
from scripts.joint_experiment.common import COUNTS, OUT, five_file, source_for


_ENVS = {}
SEED = 65015


def batch(job):
    params, seed, ids, parents = job
    if params not in _ENVS:
        _ENVS[params] = RopeEnv(RopeScales(*params), active_joints=5, settings_overrides={"settle_limit": 8})
    env = _ENVS[params]
    rows = []
    numerics = constraints = dropped = 0
    for id_, parent in zip(ids, parents):
        rng = np.random.default_rng([SEED, seed, int(id_)])
        for _ in range(8):
            q = np.column_stack((parent[:9].reshape(3, 3), env.space.sample_wrist(rng)))
            action = np.r_[q.ravel(), parent[-3:]]
            env.reset()
            trial = env.execute(action)
            if trial["valid"]:
                trial["source_id"] = int(id_)
                trial["j6_error"] = float(np.max(np.abs(trial["joint_trajectory"][:, 5] - env.robot.home[5])))
                trial["wrist_span"] = np.ptp(trial["joint_trajectory"][:, 3:5], axis=0)
                rows.append(trial)
                break
            numerics += trial["executed"]
            constraints += not trial["executed"]
        else:
            dropped += 1
    return rows, numerics, constraints, dropped


def collect(out, split, pool):
    path = five_file(out, split)
    temp = path.with_suffix(".partial.h5")
    count = COUNTS[split]
    rng = np.random.default_rng([SEED, list(COUNTS).index(split)])
    start = perf_counter()
    with h5py.File(source_for(split)) as raw, h5py.File(temp, "w") as file:
        assert raw.attrs["split"] == split
        file.attrs.update(split=split, active_joints=5, control_dt=raw.attrs["control_dt"], source=str(source_for(split)))
        for physics, source in raw.items():
            total = len(source["action"])
            ids = np.sort(rng.choice(total, min(total, count), replace=False))
            parents = source["action"][ids]
            params = tuple(source.attrs["physical_params"])
            seed = int(rng.integers(2**30))
            tasks = [(params, seed, ids[i:i+18], parents[i:i+18]) for i in range(0, len(ids), 18)]
            group = file.create_group(physics)
            _allocate(group, len(ids), action_dim=18, resizable=True)
            group.create_dataset("source_id", shape=(len(ids),), dtype="i4", maxshape=(None,), chunks=True)
            group.create_dataset("j6_error", shape=(len(ids),), dtype="f4", maxshape=(None,), chunks=True)
            group.create_dataset("wrist_span", shape=(len(ids), 2), dtype="f4", maxshape=(None, 2), chunks=True)
            offset = numerical = constraint = omitted = 0
            for rows, warnings, rejected, dropped in pool.map(batch, tasks):
                if rows:
                    _write(group, offset, rows)
                    offset += len(rows)
                numerical += warnings
                constraint += rejected
                omitted += dropped
            if not offset:
                raise RuntimeError(f"no stable five-joint actions in {split}/{physics}")
            if offset < len(ids):
                for dataset in group.values():
                    dataset.resize(offset, axis=0)
            group.attrs.update(physical_params=params, numerical_rejections=numerical,
                               constraint_rejections=constraint, omitted_parents=omitted)
            print(f"{split} {physics}: {offset}/{len(ids)} parents, {numerical} simulation rejects "
                  f"({perf_counter() - start:.1f}s)", flush=True)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split in COUNTS:
            if not five_file(args.out, split).exists():
                collect(args.out, split, pool)


if __name__ == "__main__":
    main()
