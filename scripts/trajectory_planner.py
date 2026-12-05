"""Rank CFM actions by complete MuJoCo trajectories in a separate planning environment."""

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv
from envs.trajectory import measure


def rope_curvature(positions):
    """RMS centreline curvature (1/m), averaged in energy over the most bent 10% of frames."""
    segments = np.diff(positions, axis=1)
    lengths = np.linalg.norm(segments, axis=-1)
    if not lengths.size or not np.isfinite(lengths).all() or np.any(lengths <= 0):
        return np.inf
    if lengths.shape[1] == 1:
        return 0.0
    left, right = segments[:, :-1], segments[:, 1:]
    angles = np.arctan2(np.linalg.norm(np.cross(left, right), axis=-1),
                        (left * right).sum(axis=-1))
    # A turning angle spans half of each adjacent segment. Integrate kappa²
    # over those arc lengths so mesh density does not set the cost scale.
    arc = 0.5 * (lengths[:, :-1] + lengths[:, 1:])
    energy = (angles ** 2 / arc).sum(axis=1) / arc.sum(axis=1)
    count = int(np.ceil(0.10 * len(energy)))
    return float(np.sqrt(np.partition(energy, -count)[-count:].mean()))


class TrajectoryPlanner:
    def __init__(self, env, settings):
        self.env = env
        self.speed_weight = settings["speed_weight"]
        self.min_speed = settings["min_tip_speed_m_s"]
        self.limit_weight = settings["limit_weight"]
        self.margin = settings["joint_margin_fraction"]
        self.curvature_weight = settings.get("curvature_weight", 0.0)
        self.curvature_reference = settings.get("curvature_reference_m_inv", 10.0)
        if (not np.isfinite([self.speed_weight, self.min_speed, self.limit_weight, self.margin,
                             self.curvature_weight, self.curvature_reference]).all()
                or self.curvature_weight < 0 or self.curvature_reference <= 0
                or min(self.speed_weight, self.limit_weight) < 0 or self.min_speed <= 0
                or not 0 < self.margin <= 0.5):
            raise ValueError("invalid trajectory cost weights or reference scales")

    @classmethod
    def from_env(cls, execution_env, *, matched=False):
        kwargs = {"active_joints": execution_env.space.active_joints, "obstacles": execution_env.obstacles}
        if matched:
            env = RopeEnv(execution_env.scales, settings_overrides=execution_env.settings, **kwargs)
        else:
            env = RopeEnv(settings_overrides={"settle_limit": 8}, **kwargs)
        return cls(env, config("train")["initial_cfm"]["planning"])

    def cost(self, result, goal, threshold):
        score = measure(result, goal, threshold)
        space = self.env.space
        q = result["joint_trajectory"][:, :space.active_joints]
        gap = np.minimum(q - space.lower, space.upper - q) / (space.upper - space.lower)
        clearance = float(gap.min())
        goal_cost = score["distance_m"] / threshold
        speed_cost = self.speed_weight * max(0.0, 1 - score["speed_m_s"] / self.min_speed) ** 2
        limit_cost = self.limit_weight * max(0.0, 1 - clearance / self.margin) ** 2
        curvature, curvature_cost = None, 0.0
        if self.curvature_weight:
            curvature = rope_curvature(result["rope_trajectory"])
            curvature_cost = self.curvature_weight * (curvature / self.curvature_reference) ** 2
        return {"cost": goal_cost + speed_cost + limit_cost + curvature_cost, "goal_cost": goal_cost,
                "curvature_m_inv": curvature, "curvature_cost": curvature_cost,
                "speed_cost": speed_cost, "limit_cost": limit_cost, "distance_m": score["distance_m"],
                "speed_m_s": score["speed_m_s"], "joint_margin_fraction": clearance}

    def choose(self, actions, goal, threshold):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("goal distance scale must be positive and finite")
        best, action = None, None
        completed = 0
        for candidate in actions:
            self.env.reset(goal)
            result = self.env.execute(candidate, record_full=False, record_collision=False,
                                      record_rope=self.curvature_weight > 0)
            if result["valid"]:
                score = self.cost(result, goal, threshold)
                if np.isfinite(score["cost"]):
                    completed += 1
                    if best is None or score["cost"] < best["cost"]:
                        action, best = candidate, score
        return action, {"planning_rollouts": len(actions), "scored_rollouts": completed,
                        "planned": best}
