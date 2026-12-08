"""Action space (4 evenly timed waypoints x 5 joints + duration = 21-D) and 4D goal geometry."""

import numpy as np
from scipy.interpolate import CubicSpline

from envs.config import config


def _cubic_peaks(spline):
    """Exact derivative peaks on each closed polynomial interval."""
    a, b, c, d = spline.c
    h = np.diff(spline.x)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        turn = -b / (3 * a)
        discriminant = b * b - 3 * a * c
        root = np.sqrt(np.maximum(discriminant, 0))
        left = (-b - root) / (3 * a)
        right = (-b + root) / (3 * a)
        linear = -c / (2 * b)

    def inside(t, condition=True):
        return np.where(np.isfinite(t) & (t > 0) & (t < h) & condition, t, 0)

    positions = np.stack([((a * t + b) * t + c) * t + d for t in
                          (0, h, inside(left, discriminant >= 0),
                           inside(right, discriminant >= 0), inside(linear, a == 0))])
    speed = np.max(np.abs(np.stack([(3 * a * t + 2 * b) * t + c for t in
                                   (0, h, inside(turn))])), axis=(0, 1))
    accel = np.max(np.abs(np.stack([2 * b, 6 * a * h + 2 * b])), axis=(0, 1))
    return positions.min(axis=(0, 1)), positions.max(axis=(0, 1)), speed, accel


class ActionSpace:
    """21-D swing parameterization: 4 evenly timed waypoints for 5 joints + duration."""

    def __init__(self, active_joints=5):
        if active_joints not in (3, 5):
            raise ValueError("expected 3 or 5 active joints")
        settings = config("action")
        self.active_joints = active_joints
        self.waypoints = int(settings.get("waypoints", 4))
        self.action_dim = self.waypoints * active_joints + 1
        self.home = np.array(config("env")["home"][:active_joints], dtype=float)
        for field in ("lower", "upper", "velocity", "acceleration"):
            wrist = settings[f"wrist_{field}"] if active_joints == 5 else []
            setattr(self, field, np.array(settings[field] + wrist, dtype=float))
        self.duration = np.array(settings["duration"], dtype=float)
        self.minimum = np.r_[np.tile(self.lower, self.waypoints), [self.duration[0]]]
        self.maximum = np.r_[np.tile(self.upper, self.waypoints), [self.duration[1]]]
        self.whip_seeds = np.asarray(settings.get("whip_seeds", []), dtype=float)

    def plan(self, action, *, adjust_duration=True):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"expected a finite {self.action_dim}-D action")
        # Check waypoint bounds and duration bounds (allowing float32 serialization rounding).
        if (np.any(action[:-1] < np.minimum(self.minimum[:-1], self.minimum[:-1].astype(np.float32))) or
                np.any(action[:-1] > np.maximum(self.maximum[:-1], self.maximum[:-1].astype(np.float32)))):
            raise ValueError("waypoint out of bounds")
        dur = float(action[-1])
        if (dur < min(self.duration[0], np.float32(self.duration[0])) or
                dur > max(self.duration[1], np.float32(self.duration[1]))):
            raise ValueError("duration out of bounds")
        action = np.clip(action, self.minimum, self.maximum)
        q = np.vstack([self.home, action[:-1].reshape(self.waypoints, self.active_joints)])
        unit_knots = np.linspace(0.0, 1.0, self.waypoints + 1)
        unit_spline = CubicSpline(unit_knots, q, bc_type="clamped")
        lo, hi, unit_speed, unit_accel = _cubic_peaks(unit_spline)
        if np.any(lo < self.lower - 1e-9) or np.any(hi > self.upper + 1e-9):
            raise ValueError("joint position limit between waypoints")
        req_dur = float(action[-1])
        if adjust_duration:
            v_req = float(np.max(unit_speed / self.velocity))
            a_req = float(np.sqrt(np.max(unit_accel / self.acceleration)))
            req_dur = max(req_dur, v_req, a_req)
        if req_dur > self.duration[1] + 1e-9:
            raise ValueError("joint speed or acceleration limit")
        req_dur = min(req_dur, float(self.duration[1]))
        spline = CubicSpline(unit_knots * req_dur, q, bc_type="clamped")
        _, _, speed, accel = _cubic_peaks(spline)
        if np.any(speed > self.velocity + 1e-6) or np.any(accel > self.acceleration + 1e-5):
            raise ValueError("joint speed or acceleration limit")
        return spline

    def sample(self, rng):
        """Sample reference cast variations and broader exploratory swings."""
        while True:
            if self.active_joints == 5 and len(self.whip_seeds) and rng.random() < 0.75:
                seed = self.whip_seeds[rng.integers(len(self.whip_seeds))]
                points = seed[:-1].reshape(self.waypoints, self.active_joints).copy()
                # Shift the swing plane and perturb joints while preserving the phase order.
                points[:, 0] += rng.uniform(-0.35, 0.35)
                points += rng.normal(size=points.shape) * [0.07, 0.05, 0.08, 0.09, 0.10]
                duration = np.clip(seed[-1] + rng.uniform(-0.20, 0.08), *self.duration)
            else:
                points = self._exploratory_waypoints(rng)
                duration = rng.uniform(1.2, 2.4)
            action = np.r_[points.ravel(), duration]
            try:
                spline = self.plan(action)
                return np.r_[points.ravel(), float(spline.x[-1])]
            except ValueError:
                continue

    def _exploratory_waypoints(self, rng):
        pan_mid = rng.uniform(-2.50, -0.64)
        pan_delta = rng.uniform(-0.75, 0.75)
        pan_seq = np.clip(
            [pan_mid - 0.5 * pan_delta, pan_mid - 0.1 * pan_delta,
             pan_mid + 0.4 * pan_delta, pan_mid + 0.3 * pan_delta],
            self.lower[0], self.upper[0],
        )
        sl_wind = rng.uniform(-2.15, -1.75)
        sl_strike = rng.uniform(-1.55, -0.75)
        el_wind = rng.uniform(0.95, 1.75)
        el_strike = rng.uniform(-0.35, 1.15)
        columns = [
            pan_seq,
            [sl_wind, 0.55 * sl_wind + 0.45 * sl_strike, sl_strike, 0.85 * sl_strike + 0.15 * sl_wind],
            [el_wind, 0.55 * el_wind + 0.45 * el_strike, el_strike, 0.80 * el_strike + 0.20 * el_wind],
        ]
        if self.active_joints == 5:
            w1_wind = rng.uniform(-3.15, -2.40)
            w1_strike = rng.uniform(-2.10, -0.35)
            columns.append([
                w1_wind, 0.55 * w1_wind + 0.45 * w1_strike, w1_strike, 0.80 * w1_strike + 0.20 * w1_wind,
            ])
            w2_wind = rng.uniform(0.60, 2.50)
            w2_sweep = rng.uniform(-0.90, 0.90)
            columns.append(np.clip(
                [w2_wind, w2_wind + 0.45 * w2_sweep, w2_wind + w2_sweep, w2_wind + 0.85 * w2_sweep],
                self.lower[4], self.upper[4],
            ))
        return np.column_stack(columns)


def resample(times, points, count=64):
    return np.column_stack([np.interp(np.linspace(times[0], times[-1], count),
                                     times, axis) for axis in points.T])


def workspace_cone_mask(points, env_settings=None):
    """True for 3D points inside the 30-deg cone workspace (radii [1.6, 2.3] m, z <= 2.5 m)."""
    settings = env_settings or config("env")
    ws = settings["workspace"]
    base = np.asarray(settings["base_pos"], dtype=float)
    pts = np.asarray(points, dtype=float)
    rel = pts - base
    r = np.linalg.norm(rel, axis=-1)
    cos_min = np.cos(np.radians(ws["cone_deg"]))
    cos_ang = rel[..., 1] / np.maximum(r, 1e-8)
    return ((r >= ws["radius_min"]) & (r <= ws["radius_max"])
            & (cos_ang >= cos_min)
            & (pts[..., 2] <= ws["max_z"])
            & (pts[..., 2] >= ws["min_z"]))


def sample_workspace_goals(count, rng, env_settings=None):
    """Uniformly sample 4D workspace goals (position + arrival angle) in the cone."""
    settings = env_settings or config("env")
    ws = settings["workspace"]
    base = np.asarray(settings["base_pos"], dtype=float)
    positions = []
    while len(positions) < count:
        batch = max(count * 4, 256)
        u = rng.uniform(ws["radius_min"] ** 3, ws["radius_max"] ** 3, batch) ** (1.0 / 3.0)
        cos_theta = rng.uniform(np.cos(np.radians(ws["cone_deg"])), 1.0, batch)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
        phi = rng.uniform(0.0, 2.0 * np.pi, batch)
        pts = base + np.column_stack([
            u * sin_theta * np.cos(phi),
            u * cos_theta,
            u * sin_theta * np.sin(phi),
        ])
        valid = pts[workspace_cone_mask(pts, settings)]
        positions.extend(valid[:count - len(positions)])
    positions = np.asarray(positions[:count], dtype=np.float32)
    angles = rng.uniform(-np.pi, np.pi, count).astype(np.float32)
    dir_2d = np.column_stack([np.cos(angles), np.sin(angles)]).astype(np.float32)
    goals_4d = np.hstack([positions, dir_2d]).astype(np.float32)
    return positions, angles, dir_2d, goals_4d


def sphere_tangent_basis(point, base_pos=None):
    """Orthonormal basis (r_hat, u_up, u_right) on the arm-centered sphere at ``point``."""
    base = np.asarray(config("env")["base_pos"] if base_pos is None else base_pos, dtype=float)
    rel = np.asarray(point, dtype=float) - base
    norm = float(np.linalg.norm(rel))
    r_hat = rel / max(norm, 1e-8)
    up_world = np.array([0.0, 0.0, 1.0])
    u_up = up_world - np.dot(up_world, r_hat) * r_hat
    up_norm = float(np.linalg.norm(u_up))
    if up_norm < 1e-6:
        u_up = np.array([0.0, 1.0, 0.0]) - r_hat[1] * r_hat
        up_norm = float(np.linalg.norm(u_up))
    u_up /= up_norm
    u_right = np.cross(r_hat, u_up)
    u_right /= max(float(np.linalg.norm(u_right)), 1e-8)
    return r_hat, u_up, u_right


def project_arrival(velocity, point, base_pos=None):
    """Project tip velocity onto the sphere tangent plane at ``point``."""
    r_hat, u_up, u_right = sphere_tangent_basis(point, base_pos)
    vel = np.asarray(velocity, dtype=float)
    v_tan = vel - np.dot(vel, r_hat) * r_hat
    speed = float(np.linalg.norm(v_tan))
    if speed < 1e-9:
        return np.array([1.0, 0.0]), u_up.copy(), 0.0
    dir_3d = v_tan / speed
    dir_2d = np.array([float(np.dot(dir_3d, u_up)), float(np.dot(dir_3d, u_right))])
    return dir_2d, dir_3d, speed


def direction_from_2d(point, dir_2d, base_pos=None):
    """Convert 2D arrival direction (cos theta, sin theta) at ``point`` to a 3D tangent vector."""
    _, u_up, u_right = sphere_tangent_basis(point, base_pos)
    c, s = float(dir_2d[0]), float(dir_2d[1])
    norm = float(np.hypot(c, s))
    if norm < 1e-9:
        return u_up.copy()
    return (c * u_up + s * u_right) / norm


def split_goal(goal):
    """Accept either 3D position or 5D (pos + cos, sin) goal vector."""
    arr = np.asarray(goal, dtype=float)
    if arr.shape == (5,):
        return arr[:3], arr[3:]
    if arr.shape == (3,):
        return arr, None
    raise ValueError(f"expected 3D or 5D goal, got shape {arr.shape}")


def goal_error(trajectory, goal):
    pos, _ = split_goal(goal)
    difference = pos - trajectory
    squared = np.einsum("ij,ij->i", difference, difference)
    nearest = squared.argmin()
    return float(np.sqrt(squared[nearest])), difference[nearest]


def nearest_frame(trajectory, goal):
    """Index and distance of the closest recorded tip position."""
    pos, _ = split_goal(goal)
    difference = pos - np.asarray(trajectory)
    distance = np.linalg.norm(difference, axis=-1)
    frame = int(distance.argmin())
    return frame, float(distance[frame])


def tip_speed(trajectory, frame, period):
    """Finite-difference tip speed at a recorded frame (m/s)."""
    tip = np.asarray(trajectory)
    previous = max(frame - 1, 0)
    return float(np.linalg.norm(tip[frame] - tip[previous]) / period)


def lift_action(action, active_joints, home):
    """Widen a 3-joint action to ``active_joints`` by inserting wrist waypoints.

    The raw rollout library is 12-D (3 joints). The 5-joint Part 1 line needs
    18-D actions, so wrist waypoints are inserted at the home posture. The
    caller can perturb them afterwards; keeping them at home is a valid,
    in-bounds starting point.
    """
    action = np.asarray(action, dtype=float)
    if active_joints == 3:
        return action
    if active_joints != 5:
        raise ValueError("expected 3 or 5 active joints")
    if action.shape[-1] != 12:
        raise ValueError(f"cannot lift a {action.shape[-1]}-D action to 5 joints")
    points = action[:-3].reshape(3, 3)
    wrist = np.tile(np.asarray(home, dtype=float)[3:5], (3, 1))
    return np.r_[np.column_stack((points, wrist)).ravel(), action[-3:]]


def measure(result, goal, threshold=0.05, direction=None, *,
            angle_threshold_deg=10.0, min_speed_m_s=1.0, base_pos=None):
    """Score one rollout for 3D position or 4D (position + arrival direction)."""
    pos, goal_dir = split_goal(goal)
    if direction is None:
        direction = goal_dir
    tip = result["tip_trajectory"]
    times = result["times"]
    frame, distance = nearest_frame(tip, pos)
    period = float(times[1] - times[0])
    vel_vec = (tip[frame] - tip[max(frame - 1, 0)]) / period
    speed = float(np.linalg.norm(vel_vec))
    angle_error_deg = 0.0
    speed_along = speed
    pos_hit = distance <= threshold
    if direction is not None:
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.shape == (2,):
            target_dir_3d = direction_from_2d(pos, dir_arr, base_pos)
        elif dir_arr.shape == (3,):
            n = float(np.linalg.norm(dir_arr))
            target_dir_3d = dir_arr / max(n, 1e-8)
        else:
            raise ValueError(f"expected 2D or 3D direction, got shape {dir_arr.shape}")
        _, proj_3d, proj_speed = project_arrival(vel_vec, pos, base_pos)
        if proj_speed > 1e-6:
            cos_err = float(np.clip(np.dot(proj_3d, target_dir_3d), -1.0, 1.0))
            angle_error_deg = float(np.degrees(np.arccos(cos_err)))
        else:
            angle_error_deg = 180.0
        speed_along = float(np.dot(vel_vec, target_dir_3d))
        success = bool(pos_hit and angle_error_deg <= angle_threshold_deg and speed_along >= min_speed_m_s)
    else:
        success = bool(pos_hit)
    return {
        "success": success,
        "pos_success": bool(pos_hit),
        "cost": distance,
        "distance_m": distance,
        "error_vector": (pos - tip[frame]).tolist(),
        "frame": frame,
        "phase": float(times[frame] / times[-1]),
        "velocity": vel_vec,
        "speed_m_s": speed,
        "angle_error_deg": angle_error_deg,
        "speed_along_m_s": speed_along,
    }
