"""Rank CFM and TRACE actions by complete MuJoCo trajectories (Paper Eq. 4).

    J(w) = L_target + L_spd + L_lim + L_curv
    M(w) = max{L_target_gate, L_spd_gate, L_lim_gate} <= 1

Unlike the earlier implementation that penalized tip acceleration (causing slow
pendulum-like motions), ``L_spd`` here follows Paper Sec. IV-B1 and penalizes
insufficient tip speed along the arrival direction, encouraging dynamic whips.
"""

import numpy as np

from envs.config import config
from envs.rope_env import RopeEnv
from envs.trajectory import measure, split_goal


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
        self.velocity_margin = settings.get("velocity_margin_fraction", 0.05)
        self.direction_weight = settings.get("direction_weight", 1.0)
        self.angle_threshold_deg = settings.get("angle_threshold_deg", 10.0)
        self.curvature_weight = settings.get("curvature_weight", 0.25)
        self.obstacle_curvature_weight = settings.get("obstacle_curvature_weight", 0.80)
        self.wrap_curvature_weight = settings.get("wrap_curvature_weight", 0.15)
        self.curvature_reference = settings.get("curvature_reference_m_inv", 6.0)
        finite = [self.speed_weight, self.min_speed, self.limit_weight,
                  self.margin, self.velocity_margin, self.direction_weight,
                  self.angle_threshold_deg, self.curvature_weight,
                  self.obstacle_curvature_weight, self.wrap_curvature_weight,
                  self.curvature_reference]
        if (not np.isfinite(finite).all() or self.curvature_weight < 0
                or self.obstacle_curvature_weight < 0 or self.wrap_curvature_weight < 0
                or self.curvature_reference <= 0 or self.angle_threshold_deg <= 0
                or min(self.speed_weight, self.limit_weight, self.direction_weight) < 0
                or self.min_speed < 0 or not 0 < self.margin <= 0.5
                or not 0 < self.velocity_margin <= 1):
            raise ValueError("invalid trajectory cost weights or reference scales")

    @classmethod
    def from_env(cls, execution_env, *, matched=False):
        kwargs = {"active_joints": execution_env.space.active_joints, "obstacles": execution_env.obstacles}
        if matched:
            env = RopeEnv(execution_env.scales, settings_overrides=execution_env.settings, **kwargs)
        else:
            env = RopeEnv(settings_overrides={"settle_limit": 8.0}, **kwargs)
        return cls(env, config("train")["initial_cfm"]["planning"])

    def target_cost(self, score, threshold, has_direction):
        """L_target: position error / threshold + direction error / angle_threshold."""
        pos_norm = score["distance_m"] / threshold
        if not has_direction:
            return pos_norm, pos_norm
        dir_norm = score["angle_error_deg"] / self.angle_threshold_deg
        cost = pos_norm + self.direction_weight * dir_norm
        gate = max(pos_norm, dir_norm)
        return cost, gate

    def speed_cost(self, score, has_direction):
        """L_spd: penalize insufficient tip speed (Paper IV-B1)."""
        speed = score["speed_along_m_s"] if has_direction else score["speed_m_s"]
        if self.min_speed <= 0:
            return 0.0, 0.0
        spd = max(float(speed), 0.05)
        ratio = self.min_speed / spd
        shortfall = max(0.0, self.min_speed - spd) / self.min_speed
        return self.speed_weight * ratio + 2.0 * shortfall, ratio

    def limit_cost(self, result, space, *, allow_contact=False, hit_time=None):
        """L_lim: joint-position/velocity margins plus collision and obstacle-contact gates."""
        q = np.asarray(result["joint_trajectory"])[:, :space.active_joints]
        gap = np.minimum(q - space.lower, space.upper - q) / (space.upper - space.lower)
        clearance = float(gap.min())
        position = max(0.0, 1.0 - clearance / self.margin) ** 2
        velocity = 0.0
        used_vel = 0.0
        if len(q) > 1:
            step = float(result["times"][1] - result["times"][0])
            used_vel = float((np.abs(np.diff(q, axis=0)) / step / space.velocity).max())
            excess = max(0.0, used_vel - (1.0 - self.velocity_margin)) / self.velocity_margin
            velocity = min(excess, 2.0) ** 2
        col_arr = np.asarray(result.get("collision", (False, False, False)), dtype=bool).ravel()
        obs_col = bool(result.get("obstacle_collision", False))
        arm_obs_col = bool(result.get("arm_obstacle_collision", False))
        if allow_contact:
            ground_col = bool(col_arr[0]) if col_arr.size >= 1 else False
            scene_col = bool(col_arr[1]) if col_arr.size >= 2 else False
            self_col = bool(col_arr[2]) if col_arr.size >= 3 else False
            first_obs = result.get("first_obstacle_contact_s")
            wrap_ok = bool(
                obs_col
                and first_obs is not None
                and hit_time is not None
                and float(hit_time) >= float(first_obs) + 0.03
            )
            bad_contact = ground_col or self_col or arm_obs_col or (scene_col and not obs_col)
            collided = bool(bad_contact or not wrap_ok)
        else:
            collided = bool(np.any(col_arr) or obs_col or arm_obs_col)
        collision_penalty = 10.0 if collided else 0.0
        cost = self.limit_weight * (position + velocity) + collision_penalty
        gate = 2.0 if collided or clearance < 0.0 or used_vel > 1.05 else max(0.0, 1.0 - clearance / self.margin)
        return cost, gate, clearance, collided

    def cost(self, result, goal, threshold=0.05, direction=None, allow_contact=False):
        pos, goal_dir = split_goal(goal)
        if direction is None:
            direction = goal_dir
        has_direction = direction is not None
        score = measure(result, pos, threshold, direction=direction,
                        angle_threshold_deg=self.angle_threshold_deg,
                        min_speed_m_s=self.min_speed)
        hit_time = float(result["times"][score["frame"]])
        target, target_gate = self.target_cost(score, threshold, has_direction)
        speed, speed_gate = self.speed_cost(score, has_direction)
        limit, limit_gate, clearance, collided = self.limit_cost(
            result, self.env.space, allow_contact=allow_contact, hit_time=hit_time,
        )
        curvature, curvature_cost = None, 0.0
        has_obstacles = bool(
            len(getattr(self.env, "obstacle_ids", ()))
            or len(getattr(self.env, "obstacles", ()))
        )
        if self.curvature_weight and "rope_trajectory" in result:
            curvature = rope_curvature(result["rope_trajectory"])
            if allow_contact:
                curv_w = self.wrap_curvature_weight
            elif has_obstacles:
                curv_w = self.obstacle_curvature_weight
            else:
                curv_w = self.curvature_weight
            curvature_cost = curv_w * (curvature / self.curvature_reference) ** 2
        m_gate = max(target_gate, speed_gate, limit_gate)
        return {
            "cost": target + speed + limit + curvature_cost,
            "m_gate": float(m_gate),
            "accepted": bool(m_gate <= 1.0),
            "target_cost": target,
            "speed_cost": speed,
            "limit_cost": limit,
            "curvature_cost": curvature_cost,
            "curvature_m_inv": curvature,
            "distance_m": score["distance_m"],
            "angle_error_deg": score["angle_error_deg"],
            "speed_m_s": score["speed_m_s"],
            "speed_along_m_s": score["speed_along_m_s"],
            "joint_margin_fraction": clearance,
            "collision": collided,
            "obstacle_collision": bool(result.get("obstacle_collision", False)),
        }

    def choose(self, actions, goal, threshold, direction=None, allow_contact=False):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("goal distance scale must be positive and finite")
        best, action = None, None
        completed = 0
        use_substeps = bool(
            len(getattr(self.env, "obstacle_ids", ()))
            or len(getattr(self.env, "obstacles", ()))
        )
        for candidate in actions:
            self.env.reset(goal[:3])
            result = self.env.execute(candidate, record_full=False, record_collision=True,
                                      record_rope=self.curvature_weight > 0,
                                      collision_substeps=use_substeps)
            if not result["valid"]:
                continue
            score = self.cost(result, goal, threshold, direction, allow_contact=allow_contact)
            if not np.isfinite(score["cost"]):
                continue
            completed += 1
            if best is None or score["cost"] < best["cost"]:
                action, best = candidate, score
        return action, {"planning_rollouts": len(actions), "scored_rollouts": completed,
                        "planned": best}
