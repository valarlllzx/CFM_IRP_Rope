"""Evaluate obstacle-conditioned CFM policies on named and randomized obstacle scenes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import inspect
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from envs.config import RUNS_DIR, config
from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    ObstacleScene,
    ObstacleSpec,
    load_obstacle_scenes,
    validate_obstacle_clearance,
)
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import split_goal, workspace_cone_mask
from models.policy import load_policy
from scripts.evaluate import physics_overrides
from scripts.solve import (
    encode_obstacle_slots,
    oracle_obstacle_boxes,
    solve_global_cfm,
)
from scripts.trajectory_planner import TrajectoryPlanner


_POLICY_CACHE = {}
_RGBD_PERCEPTOR = None


def _get_policy(path):
    key = str(path)
    if key not in _POLICY_CACHE:
        _POLICY_CACHE[key] = load_policy(Path(path))
    return _POLICY_CACHE[key]


def _get_rgbd_perceptor():
    global _RGBD_PERCEPTOR
    if _RGBD_PERCEPTOR is not None:
        return _RGBD_PERCEPTOR
    try:
        from envs import rgbd_perception as rp
    except ImportError as exc:
        raise RuntimeError(
            "RGB-D evaluation mode requires envs/rgbd_perception.py to be present"
        ) from exc
    for cls_name in ("RGBDPerception", "RGBDObstaclePerception", "ObstaclePerception", "RgbdPerceptor"):
        cls = getattr(rp, cls_name, None)
        if cls is not None:
            _RGBD_PERCEPTOR = cls()
            return _RGBD_PERCEPTOR
    for fn_name in ("perceive_obstacles", "detect_obstacle_boxes", "detect_obstacles", "perceive_scene_boxes"):
        fn = getattr(rp, fn_name, None)
        if callable(fn):
            _RGBD_PERCEPTOR = fn
            return _RGBD_PERCEPTOR
    raise RuntimeError("envs.rgbd_perception exposes no recognized perceptor class or function")


def _sample_clear_goal(rng, env_cfg, base_pos):
    ws = env_cfg["workspace"]
    while True:
        x = float(rng.uniform(-0.55, 0.55))
        y = float(rng.uniform(1.95, 2.25))
        z = float(rng.uniform(0.95, 2.05))
        pt = np.array([x, y, z], dtype=float)
        if workspace_cone_mask(pt[None], env_cfg)[0]:
            dist = float(np.linalg.norm(pt - base_pos))
            if ws["radius_min"] <= dist <= ws["radius_max"]:
                return pt


def generate_random_obstacle_scenes(count, *, seed=17, env_cfg=None):
    """Generate unseen clearance-validated 0/1/2-obstacle evaluation scenes."""
    env_cfg = env_cfg or config("env")
    base_pos = np.asarray(env_cfg.get("base_pos", (0.0, 0.0, 1.7)), dtype=float)
    rng = np.random.default_rng(seed)
    categories = (
        "clear_0obs",
        "front_blocking",
        "below",
        "above",
        "left",
        "right",
        "above_below",
        "left_right",
    )
    scenes = []
    idx = 0
    attempts = 0
    while len(scenes) < count and attempts < count * 40:
        attempts += 1
        cat = categories[idx % len(categories)]
        obstacles = []
        allow_contact = False
        subcat = cat
        if cat == "clear_0obs":
            goal = _sample_clear_goal(rng, env_cfg, base_pos)
        elif cat == "front_blocking":
            allow_contact = True
            hx = float(rng.uniform(0.10, 0.18))
            hy = float(rng.uniform(0.05, 0.09))
            hz = float(rng.uniform(1.00, 1.24))
            wx = float(rng.uniform(-0.18, 0.18))
            wy = float(rng.uniform(1.96, 2.10))
            obstacles = [ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(wx, wy, hz), label="rand_front_wall")]
            goal = np.array([
                float(np.clip(wx + rng.uniform(-0.12, 0.12), -0.45, 0.45)),
                float(wy + hy + rng.uniform(0.14, 0.28)),
                float(rng.uniform(1.10, min(1.85, 2.0 * hz - 0.15))),
            ])
        elif cat == "below":
            goal = np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(2.00, 2.22)), float(rng.uniform(1.22, 1.65))])
            hz = float(rng.uniform(0.32, 0.50))
            obstacles = [ObstacleSpec(
                shape="box",
                size=(float(rng.uniform(0.32, 0.52)), float(rng.uniform(0.10, 0.16)), hz),
                pos=(float(goal[0] + rng.uniform(-0.08, 0.08)), float(goal[1] - rng.uniform(0.03, 0.08)), hz),
                label="rand_below_block",
            )]
        elif cat == "above":
            goal = np.array([float(rng.uniform(-0.35, 0.35)), float(rng.uniform(2.00, 2.22)), float(rng.uniform(1.45, 1.90))])
            hz = float(rng.uniform(0.10, 0.15))
            cz = float(goal[2] + rng.uniform(0.28, 0.45) + hz)
            obstacles = [ObstacleSpec(
                shape="box",
                size=(float(rng.uniform(0.35, 0.55)), float(rng.uniform(0.10, 0.16)), hz),
                pos=(float(goal[0] + rng.uniform(-0.08, 0.08)), float(goal[1] - rng.uniform(0.03, 0.08)), cz),
                label="rand_above_beam",
            )]
        elif cat in ("left", "right"):
            side = -1.0 if cat == "left" else 1.0
            goal = np.array([float(side * rng.uniform(0.02, 0.25)), float(rng.uniform(2.00, 2.22)), float(rng.uniform(1.25, 1.75))])
            hx = float(rng.uniform(0.10, 0.15))
            hz = float(rng.uniform(0.95, 1.15))
            cx = float(goal[0] + side * (hx + rng.uniform(0.22, 0.38)))
            obstacles = [ObstacleSpec(
                shape="box",
                size=(hx, float(rng.uniform(0.10, 0.16)), hz),
                pos=(cx, float(goal[1] - rng.uniform(0.03, 0.08)), hz),
                label=f"rand_{cat}_column",
            )]
        elif cat == "above_below":
            goal = np.array([float(rng.uniform(-0.22, 0.22)), float(rng.uniform(2.02, 2.20)), float(rng.uniform(1.38, 1.68))])
            slot_half = float(rng.uniform(0.28, 0.40))
            low_top = float(goal[2] - slot_half)
            high_bot = float(goal[2] + slot_half)
            low_hz = 0.5 * low_top
            high_hz = float(rng.uniform(0.14, 0.22))
            hx = float(rng.uniform(0.45, 0.65))
            hy = float(rng.uniform(0.11, 0.16))
            cy = float(goal[1] - rng.uniform(0.01, 0.06))
            obstacles = [
                ObstacleSpec(shape="box", size=(hx, hy, low_hz), pos=(float(goal[0]), cy, low_hz), label="rand_slot_low"),
                ObstacleSpec(shape="box", size=(hx, hy, high_hz), pos=(float(goal[0]), cy, high_bot + high_hz), label="rand_slot_high"),
            ]
        else:  # left_right corridor
            goal = np.array([float(rng.uniform(-0.20, 0.20)), float(rng.uniform(2.02, 2.20)), float(rng.uniform(1.25, 1.70))])
            corridor_half = float(rng.uniform(0.25, 0.40))
            hx = float(rng.uniform(0.10, 0.14))
            hy = float(rng.uniform(0.10, 0.16))
            hz = float(rng.uniform(0.95, 1.15))
            cy = float(goal[1] - rng.uniform(0.02, 0.06))
            obstacles = [
                ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(float(goal[0] - corridor_half - hx), cy, hz), label="rand_corr_left"),
                ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(float(goal[0] + corridor_half + hx), cy, hz), label="rand_corr_right"),
            ]

        if not workspace_cone_mask(goal[None], env_cfg)[0]:
            continue
        try:
            validate_obstacle_clearance(obstacles, base_pos=base_pos, min_radius_m=DEFAULT_MIN_SURFACE_RADIUS_M)
        except ValueError:
            continue
        if any(spec.surface_distance(goal) < 0.04 for spec in obstacles):
            continue

        scenes.append(ObstacleScene(
            name=f"random_{idx:03d}_{cat}",
            category="random_0obs" if not obstacles else ("front_blocking" if allow_contact else "directional_interference"),
            subcategory=subcat,
            title=f"Random {idx} ({cat})",
            description=f"Seed {seed} generated {cat} scene",
            goal=tuple(float(v) for v in goal),
            obstacles=tuple(obstacles),
            action=None,
            expect_obstacle_collision=allow_contact,
            camera={},
        ))
        idx += 1
    if len(scenes) < count:
        raise RuntimeError(f"only generated {len(scenes)}/{count} valid random scenes")
    return scenes


def _evaluate_obstacle_rule(row, allow_contact, threshold):
    if not row.get("executed", False) or row.get("error") is None:
        return False
    if row["error"] > threshold:
        return False
    if row.get("arm_obstacle_collision", False):
        return False
    coll = row.get("collision", [False, False, False])
    if coll[0] or coll[2]:
        return False
    obs_hit = bool(row.get("obstacle_collision", False))
    first_t = row.get("first_obstacle_contact_s")
    hit_t = row.get("hit_time_s")
    if allow_contact:
        return bool(obs_hit and first_t is not None and hit_t is not None and hit_t >= first_t + 0.03)
    return not obs_hit


def evaluate_scene(scene, policy, *, perception="oracle", physics="A", planning_physics="nominal",
                   seed=17, steps=None, proposals=None, threshold=None, first_valid=False,
                   rgbd_perceptor=None):
    """Evaluate a policy on a single ObstacleScene under 'oracle' or 'rgbd' perception."""
    tr_cfg = config("train")
    ds_cfg = config("dataset")
    steps = tr_cfg["initial_cfm"]["euler_steps"] if steps is None else steps
    proposals = tr_cfg["initial_cfm"]["max_proposals"] if proposals is None else proposals
    threshold = ds_cfg["threshold"] if threshold is None else threshold
    active_joints = tr_cfg.get("active_joints", 5)

    scales = ds_cfg["train_physics"].get(physics, ds_cfg["test_physics"].get(physics))
    rope_scales = RopeScales(*scales) if scales else RopeScales()
    overrides = physics_overrides(physics)
    visual = perception == "rgbd"
    env = RopeEnv(rope_scales, visual=visual, active_joints=active_joints,
                  settings_overrides=overrides, obstacles=scene.obstacles)
    planner = None if first_valid else TrajectoryPlanner.from_env(
        env, matched=(planning_physics == "matched")
    )
    pos, dir_2d = split_goal(scene.goal)
    allow_contact = bool(scene.expect_obstacle_collision)

    if perception == "oracle":
        base_pos = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
        boxes = oracle_obstacle_boxes(scene.obstacles, inflate_m=0.04)
        obs_slots = encode_obstacle_slots(
            boxes, pos, base_pos=base_pos,
            max_slots=getattr(policy.model, "obstacle_slots", 0) or 4,
            allow_contact=allow_contact,
        )
        perceptor_arg = None
    elif perception == "rgbd":
        obs_slots = None
        perceptor_arg = rgbd_perceptor if rgbd_perceptor is not None else _get_rgbd_perceptor()
    else:
        raise ValueError(f"unsupported perception mode: {perception}")

    history = solve_global_cfm(
        env, pos, policy, seed=seed, steps=steps, proposals=proposals,
        threshold=threshold, planner=planner, first_valid=first_valid,
        direction=dir_2d, obstacle=obs_slots, allow_contact=allow_contact,
        perception=perception, rgbd_perceptor=perceptor_arg,
    )
    row = dict(history[0])
    if "action" in row and isinstance(row["action"], np.ndarray):
        row["action"] = row["action"].tolist()
    if "trajectory" in row and isinstance(row["trajectory"], np.ndarray):
        row["trajectory"] = row["trajectory"].tolist()
    row["obstacle_success"] = _evaluate_obstacle_rule(row, allow_contact, threshold)
    row["hit_5cm"] = bool(row.get("executed") and row.get("error") is not None and row["error"] <= threshold)
    row["hit_10cm"] = bool(row.get("executed") and row.get("error") is not None and row["error"] <= 0.10)
    return {
        "scene": scene.name,
        "category": scene.category,
        "subcategory": scene.subcategory,
        "n_obstacles": len(scene.obstacles),
        "allow_contact": allow_contact,
        "perception": perception,
        "physics": physics,
        "goal": list(scene.goal),
        "trial": row,
    }


def _worker_eval(job):
    model_path, scene, perception, physics, planning_physics, seed, steps, proposals, threshold, first_valid = job
    torch.set_num_threads(1)
    policy = _get_policy(model_path)
    rgbd_perceptor = _get_rgbd_perceptor() if perception == "rgbd" else None
    return evaluate_scene(
        scene, policy, perception=perception, physics=physics,
        planning_physics=planning_physics, seed=seed, steps=steps,
        proposals=proposals, threshold=threshold, first_valid=first_valid,
        rgbd_perceptor=rgbd_perceptor,
    )


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(f"not JSON serializable: {type(value)!r}")


def summarize_results(records, threshold):
    """Aggregate SR@1 and obstacle rule metrics across evaluated scenes."""
    if not records:
        return {"count": 0}
    trials = [r["trial"] for r in records]
    errors = [t["error"] for t in trials if t.get("error") is not None]
    curvs = [
        p["curvature_m_inv"] for t in trials
        if (p := t.get("planned")) and p.get("curvature_m_inv") is not None
    ]
    speeds = [t["speed_m_s"] for t in trials if t.get("speed_m_s") is not None]
    return {
        "count": len(records),
        "sr1_obstacle": float(np.mean([t.get("obstacle_success", False) for t in trials])),
        "sr_pos_5cm": float(np.mean([t.get("hit_5cm", False) for t in trials])),
        "sr_pos_10cm": float(np.mean([t.get("hit_10cm", False) for t in trials])),
        "mean_error_cm": 100.0 * float(np.mean(errors)) if errors else None,
        "mean_curvature_m_inv": float(np.mean(curvs)) if curvs else None,
        "mean_speed_m_s": float(np.mean(speeds)) if speeds else None,
        "arm_collision_rate": float(np.mean([bool(t.get("arm_obstacle_collision", False)) for t in trials])),
        "obstacle_collision_rate": float(np.mean([bool(t.get("obstacle_collision", False)) for t in trials])),
        "planning_rollouts": sum(int(t.get("planning_rollouts", 0)) for t in trials),
        "executions": sum(1 for t in trials if t.get("executed")),
        "threshold_m": threshold,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=RUNS_DIR / "obstacle_cfm")
    parser.add_argument("--checkpoint", type=Path, help="explicit checkpoint path overriding --model-dir")
    parser.add_argument("--suite", choices=("named", "random", "all"), default="all")
    parser.add_argument("--scenes", nargs="+", help="optional subset of named scenes from configs/obstacles.yaml")
    parser.add_argument("--random-count", type=int, default=16)
    parser.add_argument("--perception", nargs="+", choices=("rgbd", "oracle"), default=["rgbd", "oracle"])
    parser.add_argument("--physics", default="A")
    parser.add_argument("--planning-physics", choices=("nominal", "matched"), default="nominal")
    parser.add_argument("--first-valid-baseline", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--proposals", type=int)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "evaluation_obstacles")
    args = parser.parse_args()

    ckpt = args.checkpoint or (args.model_dir / "checkpoint.pt")
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    ds_cfg = config("dataset")
    tr_cfg = config("train")
    threshold = ds_cfg["threshold"] if args.threshold is None else args.threshold
    steps = tr_cfg["initial_cfm"]["euler_steps"] if args.steps is None else args.steps
    proposals = tr_cfg["initial_cfm"]["max_proposals"] if args.proposals is None else args.proposals

    scenes = []
    if args.suite in ("named", "all"):
        named = load_obstacle_scenes()
        if args.scenes:
            scenes.extend(named[name] for name in args.scenes)
        else:
            scenes.extend(named.values())
    if args.suite in ("random", "all") and args.random_count > 0:
        scenes.extend(generate_random_obstacle_scenes(args.random_count, seed=args.seed + 500))

    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(ckpt),
        "suite": args.suite,
        "scene_count": len(scenes),
        "physics": args.physics,
        "planning_physics": args.planning_physics,
        "threshold_m": threshold,
        "seed": args.seed,
        "by_perception": {},
    }
    t0 = perf_counter()
    for mode in args.perception:
        jobs = [
            (str(ckpt), scene, mode, args.physics, args.planning_physics,
             args.seed + i, steps, proposals, threshold, args.first_valid_baseline)
            for i, scene in enumerate(scenes)
        ]
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                records = list(pool.map(_worker_eval, jobs))
        else:
            records = [_worker_eval(job) for job in jobs]

        named_recs = [r for r in records if not r["scene"].startswith("random_")]
        rand_recs = [r for r in records if r["scene"].startswith("random_")]
        summary = {
            "overall": summarize_results(records, threshold),
            "named": summarize_results(named_recs, threshold),
            "random": summarize_results(rand_recs, threshold),
            "by_subcategory": {},
        }
        for sub in sorted({r["subcategory"] for r in records}):
            summary["by_subcategory"][sub] = summarize_results(
                [r for r in records if r["subcategory"] == sub], threshold
            )
        report["by_perception"][mode] = summary
        print(
            f"[{mode}] overall SR@1={summary['overall']['sr1_obstacle']:.3f} | "
            f"named={summary['named'].get('sr1_obstacle')} | "
            f"random={summary['random'].get('sr1_obstacle')} ({perf_counter() - t0:.1f}s)",
            flush=True,
        )
        trials_path = args.out / f"{mode}_trials.json.gz"
        with gzip.open(trials_path.with_suffix(".partial.gz"), "wt", encoding="utf-8") as stream:
            json.dump(records, stream, default=_json_default, separators=(",", ":"))
        trials_path.with_suffix(".partial.gz").replace(trials_path)

    report["seconds"] = perf_counter() - t0
    (args.out / "summary.json").write_text(
        json.dumps(report, default=_json_default, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
