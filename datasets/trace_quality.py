"""Measured trajectory quality for nominal-rope TRACE labels."""

import numpy as np

from scripts.trajectory_planner import rope_curvature


def execute_trace(env, action, goal=None, *, collision_substeps=True):
    env.reset(None if goal is None else np.asarray(goal, dtype=float)[:3])
    return env.execute(action, record_full=False, record_rope=True,
                       record_collision=True, collision_substeps=collision_substeps)


def quality(result, space, settings):
    tip = result["tip_trajectory"]
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) / np.diff(result["times"])
    joints = result["joint_trajectory"][:, :space.active_joints]
    gap = np.minimum(joints - space.lower, space.upper - joints) / (space.upper - space.lower)
    margin = float(gap.min())
    curvature = rope_curvature(result["rope_trajectory"])
    trace = settings["trace"]
    metrics = dict(curvature_m_inv=curvature, joint_margin=margin, peak_speed_m_s=float(speed.max()),
                   collision=np.asarray(result["collision"], dtype=bool))
    if metrics["collision"].any():
        return metrics, "collision"
    if not margin >= trace["min_joint_margin"]:
        return metrics, "joint_margin"
    if not curvature <= trace["max_curvature_m_inv"]:
        return metrics, "curvature"
    if not metrics["peak_speed_m_s"] >= settings["min_tip_speed"]:
        return metrics, "speed"
    return metrics, None
