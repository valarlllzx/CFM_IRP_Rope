import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from scripts.trajectory_planner import rope_curvature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--active-joints", type=int, choices=(3, 5), default=5)
    parser.add_argument("--all-physics", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    settings = config("dataset")
    physics = settings["train_physics"] | settings["test_physics"] if args.all_physics else {
        "A": settings["test_physics"]["A"]}
    report = {}
    for name, values in physics.items():
        env = RopeEnv(RopeScales(*values), active_joints=args.active_joints)
        rng = np.random.default_rng(312)
        first = env.space.sample(rng)
        reference = env.execute(first)
        env.reset()
        repeated = env.execute(first)
        if not reference["valid"] or not repeated["valid"]:
            raise RuntimeError(f"{name}: fixed swing failed")
        repeat_error = float(np.max(np.abs(reference["tip_trajectory"] - repeated["tip_trajectory"])))
        tracking, wrist, ranges, collisions, strain, curvs, peak_spds = [], [], [], [], [], [], []
        rest_length = env.settings["length"] / env.settings["links"]
        start = perf_counter()
        attempts = 0
        while len(tracking) < args.count and attempts < 2 * args.count:
            attempts += 1
            env.reset()
            trial = env.execute(env.space.sample(rng))
            if trial["valid"]:
                tracking.append(trial["tracking_error"])
                ranges.append(np.ptp(trial["tip_trajectory"], axis=0))
                wrist.append(np.max(np.abs(trial["joint_trajectory"][:, args.active_joints:]
                                          - env.robot.home[args.active_joints:])))
                collisions.append(trial["collision"])
                lengths = np.linalg.norm(np.diff(trial["rope_trajectory"], axis=1), axis=2)
                strain.append(np.max(np.abs(lengths / rest_length - 1)))
                curvs.append(rope_curvature(trial["rope_trajectory"]))
                spd = np.linalg.norm(np.diff(trial["tip_trajectory"], axis=0), axis=1) / env.period
                peak_spds.append(float(spd.max()))
        report[name] = dict(valid=len(tracking), attempts=attempts,
                            rollouts_per_second=len(tracking) / (perf_counter() - start),
                            max_repeat_error_m=repeat_error, settle_max_speed=env.settled_speed,
                            max_segment_strain=float(np.max(strain)),
                            median_tracking_error_rad=float(np.median(tracking)),
                            max_wrist_error_rad=float(np.max(wrist)),
                            median_curvature_m_inv=float(np.median(curvs)),
                            median_peak_speed_m_s=float(np.median(peak_spds)),
                            median_tip_range_m=np.median(ranges, axis=0).tolist(),
                            collision_counts=np.sum(collisions, axis=0).tolist())
        print(name, report[name], flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(v["valid"] != args.count or v["max_repeat_error_m"] > 1e-10 for v in report.values()):
        raise SystemExit("stability or reproducibility check failed")


if __name__ == "__main__":
    main()
