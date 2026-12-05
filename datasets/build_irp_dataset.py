"""Part 2: multi-scale 3-D perturbation transitions for Delta Dynamics.

Following IRP rather than the old CMA-ES expert search, this samples anchor
actions, perturbs them at several radii around the local limits, executes
each perturbation in MuJoCo and stores ``(a_t, T_t_world, da, T_{t+1}_world)``.
Every valid rollout is a training sample, whether it improves or not: a
worse action still teaches the forward dynamics.

Anchors are the raw library actions already on disk, so no policy checkpoint
is needed. The default is 3 active joints (12-D actions) to match the raw
data; ``--active-joints 5`` produces 18-D transitions instead.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import lift_action, resample


OUT = Path("data/irp/transitions.h5")
# Training configurations only. ``tip_2g`` and ``length_090`` are the held-out
# unknown-dynamics test settings used by scripts/evaluate.py; including them
# here would turn "unseen payload / unseen short rope" into in-distribution
# evaluation. v4 used the same train/test partition.
PHYSICS = ("A", "T3", "tip_1g", "tip_3g", "length_095", "length_105")


def scales_for(name):
    train = config("dataset")["train_physics"]
    return RopeScales(*train[name]) if name in train else RopeScales()


def overrides_for(name):
    settings = {"settle_limit": 8}
    if name.startswith("tip_"):
        settings["tip_mass"] = float(name.removeprefix("tip_").removesuffix("g")) / 1000
    if name.startswith("length_"):
        settings["length"] = config("env")["length"] * int(name.removeprefix("length_")) / 100
    return settings


def local_limits(action_dim):
    irp = config("train")["irp"]
    return np.r_[[irp["local_angle_limit_rad"]] * (action_dim - 3),
                 [irp["local_duration_limit_s"]] * 3].astype(np.float32)


def anchor_batch(job):
    """Execute perturbations around raw-library anchors for one physics setting."""
    path, split, name, seed, count, active_joints = job
    env = RopeEnv(scales_for(name), active_joints=active_joints, settings_overrides=overrides_for(name))
    limits = local_limits(env.space.action_dim)
    radii = config("train")["irp"]["radii"]
    rng = np.random.default_rng(seed)
    with h5py.File(path) as raw:
        source = raw[name] if name in raw else raw["A"]
        actions = source["action"][:]
    picks = rng.choice(len(actions), min(count, len(actions)), replace=False)
    rows, rejected = [], 0
    for index in picks:
        anchor = np.asarray(actions[index], dtype=float)
        if active_joints == 5:
            anchor = lift_action(anchor, 5, env.space.home)
        env.reset()
        base = env.execute(anchor, record_full=False, record_tcp=True, record_collision=False)
        if not base["valid"]:
            rejected += 1
            continue
        for radius in radii:
            delta = limits * radius * np.clip(rng.normal(0.0, 0.6, len(limits)), -1, 1)
            candidate = anchor + delta
            try:
                env.space.plan(candidate)
            except ValueError:
                continue
            env.reset()
            moved = env.execute(candidate, record_full=False, record_tcp=True, record_collision=False)
            if not moved["valid"]:
                rejected += 1
                continue
            rows.append({"anchor": anchor, "tip": resample(base["times"], base["tip_trajectory"]),
                         "delta": delta, "target": resample(moved["times"], moved["tip_trajectory"])})
    return split, name, rows, rejected


def build(out, per_physics, workers, active_joints):
    settings = config("dataset")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(f"data/raw/{split}.h5", split, name, settings["seed"] + 900 + i, per_physics, active_joints)
            for split in ("train", "val") for i, name in enumerate(PHYSICS)]
    temporary = out.with_suffix(".partial.h5")
    counts = Counter()
    with h5py.File(temporary, "w") as target, ProcessPoolExecutor(max_workers=workers) as pool:
        for split, name, rows, rejected in pool.map(anchor_batch, jobs, chunksize=1):
            group = target.require_group(split).require_group(name)
            for key in ("anchor", "tip", "delta", "target"):
                if key in group:
                    del group[key]
                group.create_dataset(key, data=np.asarray([row[key] for row in rows], dtype=np.float32),
                                     compression="lzf")
            group.attrs["rejected"] = rejected
            counts[split] += len(rows)
            print(f"irp {split} {name}: {len(rows)} transitions, {rejected} rejected", flush=True)
    temporary.replace(out)
    print(f"wrote {out}: {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-physics", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--active-joints", type=int, choices=(3, 5),
                        default=config("train").get("active_joints", 3))
    args = parser.parse_args()
    build(args.out, args.per_physics, args.workers, args.active_joints)


if __name__ == "__main__":
    main()
