"""Large-scale multi-basin obstacle action search with curvature-dominant & speed-aware screening.

Stage 1 explores a large pool of brisk swings plus multi-basin parallel CEM around
distinct target-reaching modes. Stage 2 filters strictly to qualified actions that
hit within ``--threshold`` while obeying each scene's obstacle rules, then ranks them
by a cost dominated by low rope curvature (when collision-free) and fast whip speed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from envs.config import ROOT, config
from envs.kinematics import Kinematics
from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    ObstacleSpec,
    load_obstacle_scenes,
    rope_obstacle_clearance,
    trajectory_robot_clearance,
    validate_obstacle_clearance,
)
from envs.rope_env import RopeEnv
from envs.trajectory import nearest_frame, tip_speed
from scripts.trajectory_planner import rope_curvature


_WORKER_ENVS = {}
_WORKER_KINS = {}


def _worker_init():
    global _WORKER_ENVS, _WORKER_KINS
    _WORKER_ENVS = {}
    _WORKER_KINS = {}


def _get_worker_env(scene_key, obs_entries):
    if scene_key not in _WORKER_ENVS:
        specs = tuple(ObstacleSpec.from_entry(item) for item in obs_entries)
        env = RopeEnv(obstacles=specs)
        _WORKER_ENVS[scene_key] = env
        _WORKER_KINS[scene_key] = Kinematics(env)
    return _WORKER_ENVS[scene_key]


def _get_worker_kin(scene_key, obs_entries):
    _get_worker_env(scene_key, obs_entries)
    return _WORKER_KINS[scene_key]


def _sample_exploratory(space, rng, duration_range):
    pan_mid = rng.uniform(-2.55, -0.60)
    pan_delta = rng.uniform(-0.95, 0.95)
    pan_seq = np.clip(
        [pan_mid - 0.55 * pan_delta, pan_mid - 0.15 * pan_delta,
         pan_mid + 0.35 * pan_delta, pan_mid + 0.50 * pan_delta],
        space.lower[0], space.upper[0],
    )
    sl_wind = rng.uniform(-2.20, -1.55)
    sl_strike = rng.uniform(-1.55, -0.80)
    el_wind = rng.uniform(0.80, 1.75)
    el_strike = rng.uniform(-0.30, 1.05)
    cols = [
        pan_seq,
        [sl_wind, 0.55 * sl_wind + 0.45 * sl_strike, sl_strike, 0.85 * sl_strike + 0.15 * sl_wind],
        [el_wind, 0.55 * el_wind + 0.45 * el_strike, el_strike, 0.85 * el_strike + 0.15 * el_wind],
    ]
    if space.active_joints == 5:
        w1_wind = rng.uniform(-3.15, -2.20)
        w1_strike = rng.uniform(-2.05, -0.45)
        w2_0 = rng.uniform(0.45, 2.65)
        w2_d = rng.uniform(-1.10, 1.10)
        cols.append([w1_wind, 0.55 * w1_wind + 0.45 * w1_strike, w1_strike,
                     0.85 * w1_strike + 0.15 * w1_wind])
        cols.append(np.clip([w2_0, w2_0 + 0.45 * w2_d, w2_0 + w2_d, w2_0 + 0.85 * w2_d],
                            space.lower[4], space.upper[4]))
    return np.column_stack(cols), float(rng.uniform(*duration_range))


def _sample_lateral_sweep(space, rng, duration_range):
    side = rng.choice([-1.0, 1.0])
    pan_0 = -1.5708 + side * rng.uniform(0.40, 1.15)
    pan_1 = -1.5708 - side * rng.uniform(0.20, 0.90)
    pan_seq = np.clip(
        [pan_0, 0.65 * pan_0 + 0.35 * pan_1, 0.15 * pan_0 + 0.85 * pan_1, pan_1],
        space.lower[0], space.upper[0],
    )
    sl_mid = rng.uniform(-1.90, -1.30)
    el_mid = rng.uniform(0.40, 1.40)
    cols = [
        pan_seq,
        np.clip(sl_mid + rng.uniform(-0.25, 0.25, 4), space.lower[1], space.upper[1]),
        np.clip(el_mid + rng.uniform(-0.35, 0.35, 4), space.lower[2], space.upper[2]),
    ]
    if space.active_joints == 5:
        w1_mid = rng.uniform(-2.25, -1.00)
        w2_0 = 1.5708 + side * rng.uniform(0.40, 1.15)
        w2_1 = 1.5708 - side * rng.uniform(0.40, 1.15)
        cols.append(np.clip(w1_mid + rng.uniform(-0.45, 0.45, 4), space.lower[3], space.upper[3]))
        cols.append(np.clip([w2_0, 0.55 * w2_0 + 0.45 * w2_1, w2_1, 0.85 * w2_1 + 0.15 * w2_0],
                            space.lower[4], space.upper[4]))
    return np.column_stack(cols), float(rng.uniform(*duration_range))


_SIDEARM_LEFT = np.array([-0.902, -1.993, 0.595, -1.296, 2.383])
_SIDEARM_CENTER = np.array([-1.512, -1.720, 1.124, -1.707, 1.738])
_SIDEARM_RIGHT = np.array([-1.782, -1.813, 0.978, -1.774, 0.897])


def sample_sidearm_human_action(space, kin, rng, max_planned_duration=2.35):
    """Sample a 2-phase human sidearm throw: wind up to one side, then reverse whip across."""
    for _ in range(80):
        left_to_right = bool(rng.integers(2))
        q_wind = (_SIDEARM_LEFT if left_to_right else _SIDEARM_RIGHT).copy()
        q_mid = _SIDEARM_CENTER.copy()
        q_follow = (_SIDEARM_RIGHT if left_to_right else _SIDEARM_LEFT).copy()

        # Blend wind/follow excursion scale so strokes stay brisk under the 2.0 rad/s limit.
        amp_w = float(rng.uniform(0.55, 1.05))
        amp_f = float(rng.uniform(0.45, 0.95))
        q1 = q_mid + amp_w * (q_wind - q_mid)
        q3 = q_mid + amp_f * (q_follow - q_mid)
        # Shift shoulder lift/elbow slightly upward so centrifugal tension keeps rope horizontal.
        lift_wind = float(rng.uniform(0.0, 0.28))
        lift_strike = float(rng.uniform(0.05, 0.34))
        q1[1] += lift_wind
        q_mid[1] += 0.5 * (lift_wind + lift_strike)
        q3[1] += lift_strike
        q1[2] += float(rng.uniform(-0.12, 0.22))
        q_mid[2] += float(rng.uniform(-0.12, 0.20))
        q3[2] += float(rng.uniform(-0.15, 0.22))
        q1[3] += float(rng.uniform(-0.25, 0.25))
        q3[3] += float(rng.uniform(-0.25, 0.25))
        # Natural wrist lag: cock wrist_2 slightly on wind-up side, release smoothly through follow-through.
        snap = float(rng.uniform(0.10, 0.38))
        sign_w = 1.0 if left_to_right else -1.0
        q1[4] += sign_w * snap
        q3[4] -= sign_w * 0.7 * snap
        q2 = 0.75 * q_mid + 0.25 * q3
        q4 = 0.88 * q3 + 0.12 * q2

        pts = np.clip(np.vstack([q1, q2, q3, q4]), space.lower, space.upper)
        action = np.r_[pts.ravel(), float(rng.uniform(1.15, 1.95))]
        try:
            spline = space.plan(action)
            planned_dur = float(spline.x[-1])
            if planned_dur <= max_planned_duration:
                return np.r_[pts.ravel(), planned_dur]
        except ValueError:
            continue
    return sample_brisk_action(space, rng, max_planned_duration=max_planned_duration)


def _sample_planar_human_cast(space, rng, duration_range):
    """Single-plane 2-phase human cast: clean wind-up, single whip forward, braked finish."""
    pan_mid = rng.uniform(-2.45, -0.70)
    pan_sweep = rng.uniform(-0.35, 0.35)
    pan_seq = np.clip(
        [pan_mid - 0.5 * pan_sweep, pan_mid - 0.1 * pan_sweep,
         pan_mid + 0.4 * pan_sweep, pan_mid + 0.5 * pan_sweep],
        space.lower[0], space.upper[0],
    )
    sl_wind = rng.uniform(-2.20, -1.60)
    sl_strike = rng.uniform(-1.55, -0.82)
    el_wind = rng.uniform(0.90, 1.75)
    el_strike = rng.uniform(-0.25, 1.00)
    cols = [
        pan_seq,
        [sl_wind, 0.45 * sl_wind + 0.55 * sl_strike, sl_strike, 0.90 * sl_strike + 0.10 * sl_wind],
        [el_wind, 0.45 * el_wind + 0.55 * el_strike, el_strike, 0.90 * el_strike + 0.10 * el_wind],
    ]
    if space.active_joints == 5:
        w1_wind = rng.uniform(-3.15, -2.25)
        w1_strike = rng.uniform(-2.00, -0.45)
        w2_0 = rng.uniform(0.60, 2.50)
        w2_d = rng.uniform(-0.85, 0.85)
        cols.append([w1_wind, 0.45 * w1_wind + 0.55 * w1_strike, w1_strike,
                     0.90 * w1_strike + 0.10 * w1_wind])
        cols.append(np.clip([w2_0, w2_0 + 0.45 * w2_d, w2_0 + w2_d, w2_0 + 0.90 * w2_d],
                            space.lower[4], space.upper[4]))
    return np.column_stack(cols), float(rng.uniform(*duration_range))


def sample_brisk_action(space, rng, max_planned_duration=2.30, kin=None, use_sidearm=False):
    """Sample brisk human-style 2-phase whip actions with bounded planned duration."""
    while True:
        mode = rng.random()
        if (use_sidearm or kin is not None) and mode < 0.35:
            return sample_sidearm_human_action(space, kin, rng, max_planned_duration=max_planned_duration)
        if space.active_joints == 5 and len(space.whip_seeds) and mode < 0.55:
            seed = space.whip_seeds[rng.integers(len(space.whip_seeds))]
            points = seed[:-1].reshape(space.waypoints, space.active_joints).copy()
            points[:, 0] += rng.uniform(-0.75, 0.75)
            points += rng.normal(size=points.shape) * [0.08, 0.06, 0.09, 0.10, 0.10]
            duration = float(np.clip(seed[-1] * rng.uniform(0.65, 0.88), *space.duration))
        elif mode < 0.88:
            points, duration = _sample_planar_human_cast(space, rng, (1.05, 1.85))
        else:
            points, duration = _sample_lateral_sweep(space, rng, (1.15, 2.05))

        action = np.r_[points.ravel(), duration]
        try:
            spline = space.plan(action)
            planned_dur = float(spline.x[-1])
            if planned_dur > max_planned_duration:
                continue
            return np.r_[points.ravel(), planned_dur]
        except ValueError:
            continue


def _count_joint_reversals(joints, min_swing=0.08):
    """Count major direction reversals across active joints (clean human throw <= ~1/joint)."""
    total = 0
    for col in joints.T:
        dq = np.diff(col)
        # Merge adjacent steps of the same sign and ignore tiny jitter < min_swing.
        signs = []
        accum = 0.0
        for step in dq:
            if abs(step) < 1e-6:
                continue
            if accum == 0.0 or (step > 0) == (accum > 0):
                accum += float(step)
            else:
                if abs(accum) >= min_swing:
                    signs.append(1 if accum > 0 else -1)
                accum = float(step)
        if abs(accum) >= min_swing:
            signs.append(1 if accum > 0 else -1)
        for a, b in zip(signs, signs[1:]):
            if a != b:
                total += 1
    return total


def compute_rollout_metrics(result, goal, obstacles=()):
    """Extract target accuracy, curvature, whip speeds, and human-habit motion economy."""
    tip = result["tip_trajectory"]
    tcp = result["tcp_trajectory"]
    rope = result["rope_trajectory"]
    joints = result["joint_trajectory"][:, :result["command_trajectory"].shape[1]]
    times = result["times"]
    period = float(times[1] - times[0])
    hit_tick, dist_m = nearest_frame(tip, goal)
    hit_time_s = float(times[hit_tick])
    hit_spd = tip_speed(tip, hit_tick, period)
    peak_spd = float(np.max(np.linalg.norm(np.diff(tip, axis=0), axis=1)) / period)
    curv_full = rope_curvature(rope)
    win_start = max(0, hit_tick - 15)
    win_end = min(len(times), hit_tick + 3)
    curv_strike = rope_curvature(rope[win_start:win_end])
    span_win = rope[max(0, hit_tick - 10):min(len(times), hit_tick + 5)]
    z_span = float(np.ptp(span_win[:, :, 2]))
    x_span = float(np.ptp(span_win[:, :, 0]))

    joint_path_rad = float(np.sum(np.linalg.norm(np.diff(joints, axis=0), axis=1)))
    joint_reversals = _count_joint_reversals(joints)
    tip_path_to_hit_m = float(np.sum(np.linalg.norm(np.diff(tip[:hit_tick + 1], axis=0), axis=1))) if hit_tick > 0 else 0.0
    tcp_hit = tcp[:min(len(times), hit_tick + 5)]
    tcp_x_span = float(np.ptp(tcp_hit[:, 0]))
    tcp_z_span = float(np.ptp(tcp_hit[:, 2]))

    # Sidearm counter-whip check: TCP pulls to one side of home X, then tip whips the opposite way.
    x_offset = tcp[:hit_tick + 1, 0] - tcp[0, 0]
    peak_idx = int(np.argmax(np.abs(x_offset)))
    wind_dir = float(x_offset[peak_idx])
    vx_hit = float((tip[hit_tick, 0] - tip[max(hit_tick - 1, 0), 0]) / period)
    opposite_side_whip = bool(
        abs(wind_dir) >= 0.20 and tcp_x_span >= 0.40 and vx_hit * wind_dir < -0.15
    )

    metrics = {
        "dist_m": float(dist_m),
        "hit_tick": int(hit_tick),
        "hit_time_s": hit_time_s,
        "duration_s": float(result.get("duration", times[-1])),
        "tip_speed_hit_m_s": float(hit_spd),
        "peak_tip_speed_m_s": float(peak_spd),
        "curvature_full_m_inv": float(curv_full),
        "curvature_strike_m_inv": float(curv_strike),
        "x_span_m": x_span,
        "z_span_m": z_span,
        "joint_path_rad": joint_path_rad,
        "joint_reversals": int(joint_reversals),
        "tip_path_to_hit_m": tip_path_to_hit_m,
        "tcp_x_span_m": tcp_x_span,
        "tcp_z_span_m": tcp_z_span,
        "opposite_side_whip": opposite_side_whip,
        "obs_hit": bool(result.get("obstacle_collision", False)),
        "first_obs_t_s": result.get("first_obstacle_contact_s"),
        "arm_obs_hit": bool(result.get("arm_obstacle_collision", False)),
    }
    if obstacles:
        metrics["rope_clr_m"] = float(rope_obstacle_clearance(obstacles, rope[::4]))
    return metrics


def score_candidate(metrics, *, expect_obstacle_collision=False, hit_threshold=0.05,
                    horizontal_only=False, min_hit_speed=1.5, min_peak_speed=2.4,
                    max_curvature: float | None = None):
    """Score a rollout: low curvature (dominant, no collision) + fast speed + human motion economy."""
    if metrics["arm_obs_hit"]:
        return False, np.inf, np.inf

    obs_hit = metrics["obs_hit"]
    first_obs = metrics["first_obs_t_s"]
    hit_t = metrics["hit_time_s"]
    dist = metrics["dist_m"]

    rule_ok = (
        (obs_hit and first_obs is not None and hit_t >= first_obs + 0.03)
        if expect_obstacle_collision
        else (not obs_hit)
    )
    horiz_ok = (not horizontal_only) or (
        metrics["x_span_m"] > 1.35 * max(metrics["z_span_m"], 0.05)
        and metrics.get("opposite_side_whip", True)
        and metrics.get("tcp_z_span_m", 0.0) <= 0.85
    )
    speed_ok = (metrics["tip_speed_hit_m_s"] >= min_hit_speed
                and metrics["peak_tip_speed_m_s"] >= min_peak_speed)

    # Two-regime curvature: raised late-curl sensitivity; crisp hinge in avoidance/clear, gentle in wraps.
    curv_eff = 0.55 * metrics["curvature_full_m_inv"] + 0.45 * metrics["curvature_strike_m_inv"]
    in_wrap_regime = bool(expect_obstacle_collision and obs_hit)
    if max_curvature is None:
        curv_ok = True
        eff_cap = None
    elif in_wrap_regime:
        eff_cap = max(18.0, float(max_curvature))
        curv_ok = curv_eff <= eff_cap
    else:
        eff_cap = float(max_curvature)
        curv_ok = curv_eff <= eff_cap

    qualified = bool(rule_ok and horiz_ok and dist <= hit_threshold and speed_ok and curv_ok)

    if in_wrap_regime:
        curv_cost = 0.35 * (curv_eff / 4.0)
    else:
        curv_cost = 4.20 * (curv_eff / 4.0) + 1.80 * (max(0.0, curv_eff - 4.5) / 3.0) ** 2

    # Fast whipping speed reward.
    v_ref = 3.5
    speed_cost = 0.85 * (
        v_ref / max(metrics["tip_speed_hit_m_s"], 0.25)
        + 0.65 * v_ref / max(metrics["peak_tip_speed_m_s"], 0.25)
    )

    # Human motion economy: penalize wasted joint travel, excessive direction reversals & wandering tip loops.
    joint_econ = 0.65 * max(0.0, metrics.get("joint_path_rad", 0.0) - 3.6) / 3.0
    reversal_econ = 0.55 * max(0.0, metrics.get("joint_reversals", 0) - 6) / 5.0
    tip_econ = 0.70 * max(0.0, metrics.get("tip_path_to_hit_m", 0.0) - 3.0) / 2.5
    timeliness = (0.25 * max(0.0, hit_t - 1.65)
                  + 0.20 * max(0.0, metrics["duration_s"] - hit_t - 0.35))
    plane_cost = 0.35 * metrics.get("tcp_z_span_m", 0.0) if horizontal_only else 0.0
    clr_cost = (
        12.0 * max(0.0, 0.045 - float(metrics["rope_clr_m"]))
        if (not expect_obstacle_collision and "rope_clr_m" in metrics)
        else 0.0
    )

    accuracy_cost = 0.35 * (dist / max(hit_threshold, 1e-6))
    rank_cost = float(curv_cost + speed_cost + joint_econ + reversal_econ
                      + tip_econ + timeliness + plane_cost + clr_cost + accuracy_cost)

    if qualified:
        return True, rank_cost, rank_cost

    penalty = 0.0 if rule_ok else 50.0
    if not horiz_ok:
        penalty += 4.5 + max(0.0, 1.35 * metrics["z_span_m"] - metrics["x_span_m"])
        if not metrics.get("opposite_side_whip", True):
            penalty += 3.0
        if metrics.get("tcp_z_span_m", 0.0) > 0.85:
            penalty += 2.0 * (metrics["tcp_z_span_m"] - 0.85)
    if dist > hit_threshold:
        penalty += 25.0 * (dist - hit_threshold)
    if metrics["tip_speed_hit_m_s"] < min_hit_speed:
        penalty += 1.5 * (min_hit_speed - metrics["tip_speed_hit_m_s"])
    if metrics["peak_tip_speed_m_s"] < min_peak_speed:
        penalty += 1.0 * (min_peak_speed - metrics["peak_tip_speed_m_s"])
    if not curv_ok and eff_cap is not None:
        penalty += 4.0 * (curv_eff - eff_cap)
    cem_objective = float(20.0 + penalty + 0.20 * rank_cost)
    return False, cem_objective, rank_cost


def _archive_rollout_job(job):
    seed, obs_entries = job
    env = _get_worker_env(("plain", len(obs_entries)), obs_entries)
    rng = np.random.default_rng(seed)
    action = sample_brisk_action(env.space, rng, use_sidearm=True)
    env.reset([0.0, 2.0, 1.5])
    res = env.execute(action, record_full=True, collision_substeps=False)
    if not res["valid"] or res["arm_obstacle_collision"]:
        return None
    return (
        action.astype(np.float64),
        res["tip_trajectory"].astype(np.float32),
        res["times"].astype(np.float32),
    )


def _scene_eval_job(job):
    scene_key, obs_entries, goal, action, expect_obs, threshold, horiz_only, substeps = job[:8]
    max_curv = job[8] if len(job) > 8 else None
    env = _get_worker_env(scene_key, obs_entries)
    try:
        spline = env.space.plan(action)
        action = np.r_[action[:-1], float(spline.x[-1])]
    except ValueError:
        return None
    env.reset(goal)
    res = env.execute(action, record_full=True, collision_substeps=bool(substeps or horiz_only))
    if not res["valid"] or res["arm_obstacle_collision"]:
        return None
    metrics = compute_rollout_metrics(res, goal, obstacles=env.obstacles)
    qualified, cem_obj, rank_cost = score_candidate(
        metrics,
        expect_obstacle_collision=expect_obs,
        hit_threshold=threshold,
        horizontal_only=horiz_only,
        max_curvature=max_curv,
    )
    if not np.isfinite(cem_obj):
        return None
    return qualified, cem_obj, rank_cost, metrics, np.asarray(action, dtype=float)


def _select_diverse_basins(scored_rows, count, min_action_dist=1.0):
    selected = []
    for row in scored_rows:
        act = row[4]
        if all(np.linalg.norm(act[:-1] - prev[4][:-1]) >= min_action_dist for prev in selected):
            selected.append(row)
            if len(selected) >= count:
                break
    for row in scored_rows:
        if len(selected) >= count:
            break
        if all(not np.allclose(act_r := row[4], prev[4]) for prev in selected):
            selected.append(row)
    return selected


def _collect_distinct_qualified(scored_rows, max_count=12, min_action_dist=0.15):
    selected = []
    for row in sorted(scored_rows, key=lambda r: r[2]):
        act = row[4]
        if all(np.linalg.norm(act[:-1] - prev[4][:-1]) >= min_action_dist for prev in selected):
            selected.append(row)
            if len(selected) >= max_count:
                break
    return selected


def search_scene_actions(pool, scene, archive, *, seed=17, basins=3, cem_gens=4,
                         cem_pop=16, polish_gens=3, threshold=0.045,
                         max_curvature: float | None = None, return_qualified: bool = False):
    """Multi-basin parallel CEM search followed by Stage-2 cost-function screening."""
    obs_entries = [
        {"type": s.shape, "size": list(s.size), "pos": list(s.pos) if s.pos is not None else None,
         "fromto": list(s.fromto) if s.fromto is not None else None,
         "euler": list(s.euler) if s.euler is not None else None,
         "rgba": list(s.rgba), "label": s.label}
        for s in scene.obstacles
    ]
    goal = np.asarray(scene.goal, dtype=float)
    horiz_only = (scene.subcategory == "above_below")

    # Pre-rank global archive by Euclidean distance to this scene's goal (and include current action).
    near_acts = []
    for act, tip, _ in archive:
        d = float(np.linalg.norm(tip - goal, axis=1).min())
        near_acts.append((d, act))
    near_acts.sort(key=lambda item: item[0])
    top_pool = [act for _, act in near_acts[:48]]
    if scene.action is not None:
        top_pool.append(np.asarray(scene.action, dtype=float))

    env_ref = RopeEnv(obstacles=scene.obstacles)
    if scene.expect_obstacle_collision or horiz_only:
        rng_extra = np.random.default_rng(seed + 900)
        for _ in range(96):
            top_pool.append(sample_sidearm_human_action(env_ref.space, None, rng_extra,
                                                        max_planned_duration=2.35))

    eval_jobs = [
        (scene.name, obs_entries, goal, act, scene.expect_obstacle_collision,
         threshold, horiz_only, False, max_curvature)
        for act in top_pool
    ]
    initial_rows = [r for r in pool.map(_scene_eval_job, eval_jobs, chunksize=3) if r is not None]
    initial_rows.sort(key=lambda r: r[1])
    if not initial_rows:
        raise RuntimeError(f"No valid initial candidate found for scene '{scene.name}'")

    qualified_pool = [r for r in initial_rows if r[0]]
    seeds = _select_diverse_basins(initial_rows, basins)

    span = env_ref.space.maximum - env_ref.space.minimum
    rng = np.random.default_rng(seed)

    for b_idx, basin_row in enumerate(seeds):
        mean = basin_row[4].copy()
        std = 0.045 * span
        basin_rows = [basin_row]
        stale = 0
        best_obj = basin_row[1]
        for gen in range(cem_gens):
            cands = np.clip(mean + rng.normal(0.0, 1.0, (cem_pop, len(mean))) * std,
                            env_ref.space.minimum, env_ref.space.maximum)
            jobs = [
                (scene.name, obs_entries, goal, c, scene.expect_obstacle_collision,
                 threshold, horiz_only, False, max_curvature)
                for c in cands
            ]
            scored = [r for r in pool.map(_scene_eval_job, jobs, chunksize=2) if r is not None]
            if not scored:
                continue
            for r in scored:
                if r[0]:
                    qualified_pool.append(r)
            merged = sorted(basin_rows[:4] + scored, key=lambda r: r[1])
            basin_rows = merged
            if merged[0][1] < best_obj - 0.03:
                best_obj = merged[0][1]
                stale = 0
            else:
                stale += 1
            elites = np.asarray([r[4] for r in merged[:max(3, min(5, len(merged)))]])
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), 0.012 * span)
            if stale >= 2 and merged[0][0]:
                break

    # Phase 1.5: Polish directly inside the qualified hitting manifold (dominant low curvature + fast speed).
    for p_idx in range(polish_gens):
        if not qualified_pool:
            break
        qual_sorted = sorted(qualified_pool, key=lambda r: r[2])
        elites = np.asarray([r[4] for r in qual_sorted[:min(5, len(qual_sorted))]])
        mean_q = elites.mean(axis=0)
        floor_scale = max(0.004, 0.015 * (0.65 ** p_idx))
        std_q = np.maximum(elites.std(axis=0) if len(elites) > 1 else floor_scale * span, floor_scale * span)
        cands = np.clip(mean_q + rng.normal(0.0, 1.0, (cem_pop, len(mean_q))) * std_q,
                        env_ref.space.minimum, env_ref.space.maximum)
        jobs = [
            (scene.name, obs_entries, goal, c, scene.expect_obstacle_collision,
             threshold, horiz_only, False, max_curvature)
            for c in cands
        ]
        scored = [r for r in pool.map(_scene_eval_job, jobs, chunksize=2) if r is not None]
        for r in scored:
            if r[0]:
                qualified_pool.append(r)

    # Stage 2: screen all qualified hitting actions strictly with substeps=True and pick lowest rank_cost!
    if return_qualified and qualified_pool:
        distinct = _collect_distinct_qualified(qualified_pool, max_count=32, min_action_dist=0.15)
        pool_to_verify = distinct
    else:
        pool_to_verify = sorted(qualified_pool, key=lambda r: r[2])[:32] if qualified_pool else sorted(initial_rows, key=lambda r: r[1])[:8]
    verify_jobs = [
        (scene.name, obs_entries, goal, r[4], scene.expect_obstacle_collision,
         threshold, horiz_only, True, max_curvature)
        for r in pool_to_verify
    ]
    verified = [r for r in pool.map(_scene_eval_job, verify_jobs, chunksize=2) if r is not None]
    qual_verified = [r for r in verified if r[0]]
    ranked = sorted(qual_verified if qual_verified else verified, key=lambda r: (not r[0], r[2] if r[0] else r[1]))
    winner = ranked[0]

    # Final exact clearance check
    act = winner[4]
    env_ref.reset(goal)
    res = env_ref.execute(act, record_full=True, collision_substeps=True)
    arm_clr = trajectory_robot_clearance(env_ref, res["joint_trajectory"][:, :5])
    rope_clr = rope_obstacle_clearance(scene.obstacles, res["rope_trajectory"][::2])
    m = compute_rollout_metrics(res, goal, obstacles=scene.obstacles)
    out = {
        "action": [round(float(x), 5) for x in act],
        "qualified_found": len(qual_verified),
        "qualified_pool_raw": len(qualified_pool),
        "rank_cost": round(float(winner[2]), 3),
        "arm_clr": round(float(arm_clr), 3),
        "rope_clr": round(float(rope_clr), 3),
        **m,
    }
    if return_qualified:
        out["qualified_actions"] = [r[4] for r in _collect_distinct_qualified(qual_verified, max_count=32, min_action_dist=0.15)]
    return out


def _update_yaml_actions(results):
    yaml_path = ROOT / "configs" / "obstacles.yaml"
    with yaml_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    for name, info in results.items():
        if name in raw.get("scenes", {}):
            raw["scenes"][name]["action"] = [float(x) for x in info["action"]]
    with yaml_path.open("w", encoding="utf-8") as stream:
        stream.write(
            "# Named obstacle scenes organized by spatial relationship to the rope & robot.\n"
            "# Calibrated for the 30-link inextensible articulated rope model (dt = 0.001 s).\n"
            "# Hard safety rule: every obstacle geom surface stays >= 1.92 m from wall base_pos [0, 0, 1.7],\n"
            "# leaving >= 16 cm margin strictly outside the theoretical max UR5e + 0.65m stick reach (1.756 m).\n\n"
        )
        yaml.safe_dump(raw, stream, allow_unicode=True, sort_keys=False, default_flow_style=None)


def _save_archive(path, archive):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        actions=np.asarray([row[0] for row in archive], dtype=np.float64),
        tips=np.asarray([row[1] for row in archive], dtype=object),
        times=np.asarray([row[2] for row in archive], dtype=object),
    )


def _load_archive(path):
    with np.load(path, allow_pickle=True) as data:
        return [
            (np.asarray(act, dtype=np.float64),
             np.asarray(tip, dtype=np.float32),
             np.asarray(tm, dtype=np.float32))
            for act, tip, tm in zip(data["actions"], data["tips"], data["times"])
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-rollouts", type=int, default=420)
    parser.add_argument("--save-archive", type=Path)
    parser.add_argument("--load-archive", nargs="+", type=Path)
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--basins", type=int, default=3)
    parser.add_argument("--gens", type=int, default=4)
    parser.add_argument("--pop", type=int, default=16)
    parser.add_argument("--polish-gens", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.045)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--scenes", nargs="+")
    parser.add_argument("--max-curvature", type=float,
                        help="cap blended curvature (m^-1) for contact-free scenes "
                             "(default: train.yaml initial_cfm.planning.max_search_curvature_m_inv)")
    parser.add_argument("--write-config", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    scenes = load_obstacle_scenes()
    selected = list(scenes.values()) if not args.scenes else [scenes[n] for n in args.scenes]
    max_curvature = args.max_curvature
    if max_curvature is None:
        max_curvature = config("train")["initial_cfm"]["planning"].get("max_search_curvature_m_inv")
    t0 = perf_counter()

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as pool:
        if args.load_archive:
            archive = []
            for arch_path in args.load_archive:
                if arch_path.is_file():
                    archive.extend(_load_archive(arch_path))
            print(f"Loaded {len(archive)} swings from {len(args.load_archive)} archive(s) ({perf_counter() - t0:.1f}s)",
                  flush=True)
        else:
            archive = []
            batch_size = max(args.workers * 16, 64)
            for start in range(0, args.archive_rollouts, batch_size):
                end = min(start + batch_size, args.archive_rollouts)
                archive_jobs = [(args.seed + i, ()) for i in range(start, end)]
                archive.extend(r for r in pool.map(_archive_rollout_job, archive_jobs, chunksize=4) if r is not None)
                print(f"Stage 1 base archive {end}/{args.archive_rollouts}: {len(archive)} valid ({perf_counter() - t0:.1f}s)",
                      flush=True)
            if args.save_archive is not None:
                _save_archive(args.save_archive, archive)
                print(f"Saved base archive to {args.save_archive}", flush=True)

        if args.archive_only:
            return

        results = {}
        for idx, scene in enumerate(selected):
            validate_obstacle_clearance(scene.obstacles, config("env")["base_pos"], DEFAULT_MIN_SURFACE_RADIUS_M)
            res = search_scene_actions(
                pool, scene, archive,
                seed=args.seed + 1000 * (idx + 1),
                basins=args.basins, cem_gens=args.gens, cem_pop=args.pop,
                polish_gens=args.polish_gens, threshold=args.threshold,
                max_curvature=max_curvature,
            )
            results[scene.name] = res
            print(
                f"[{scene.name}] qualified={res['qualified_found']} (raw {res['qualified_pool_raw']}) | "
                f"cost={res['rank_cost']:.3f} | dist={100*res['dist_m']:.2f}cm @ {res['hit_time_s']:.2f}s | "
                f"curv={res['curvature_full_m_inv']:.2f}/{res['curvature_strike_m_inv']:.2f} m^-1 | "
                f"v={res['tip_speed_hit_m_s']:.2f}/{res['peak_tip_speed_m_s']:.2f} m/s | "
                f"j_path={res['joint_path_rad']:.2f} rev={res['joint_reversals']} tip_path={res['tip_path_to_hit_m']:.2f}m | "
                f"obs_hit={res['obs_hit']} arm_clr={res['arm_clr']:.2f}m rope_clr={res['rope_clr']:.2f}m "
                f"({perf_counter() - t0:.1f}s)",
                flush=True,
            )

    if args.write_config:
        _update_yaml_actions(results)
        print("Updated configs/obstacles.yaml with screened actions.", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote search report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
