"""Three row-major angular waypoints followed by three durations."""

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
    def __init__(self, active_joints=3):
        if active_joints not in (3, 5):
            raise ValueError("expected 3 or 5 active joints")
        settings = config("action")
        self.active_joints = active_joints
        self.action_dim = 3 * (active_joints + 1)
        self.home = np.array(config("env")["home"][:active_joints])
        for field in ("lower", "upper", "velocity", "acceleration"):
            wrist = settings[f"wrist_{field}"] if active_joints == 5 else []
            setattr(self, field, np.array(settings[field] + wrist))
        self.duration = np.array(settings["duration"])
        self.minimum = np.r_[np.tile(self.lower, 3), [self.duration[0]] * 3]
        self.maximum = np.r_[np.tile(self.upper, 3), [self.duration[1]] * 3]

    def plan(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"expected a finite {self.action_dim}-D action")
        # HDF5 labels and policy outputs store waypoints in float32. Accept
        # exactly the rounded representation of each bound, then plan in float64.
        if (np.any(action < np.minimum(self.minimum, self.minimum.astype(np.float32))) or
                np.any(action > np.maximum(self.maximum, self.maximum.astype(np.float32)))):
            raise ValueError("waypoint or duration out of bounds")
        action = np.clip(action, self.minimum, self.maximum)
        q = np.vstack([self.home, action[:-3].reshape(3, self.active_joints)])
        spline = CubicSpline(np.r_[0, np.cumsum(action[-3:])], q, bc_type="clamped")
        lo, hi, speed, accel = _cubic_peaks(spline)
        if np.any(lo < self.lower - 1e-9) or np.any(hi > self.upper + 1e-9):
            raise ValueError("joint position limit between waypoints")
        if np.any(speed > self.velocity) or np.any(accel > self.acceleration):
            raise ValueError("joint speed or acceleration limit")
        return spline

    def sample(self, rng):
        """Sample windup, swing and follow-through, then check the full spline."""
        while True:
            direction = rng.choice([-1, 1])
            yaw = rng.uniform(0.15, 0.60)
            sweep = rng.uniform(0.28, 0.88)
            points = np.array([
                [-direction * yaw, rng.uniform(-1.66, -1.00), rng.uniform(0.45, 1.08)],
                [direction * sweep, rng.uniform(-1.83, -0.88), rng.uniform(0.22, 1.15)],
                [direction * (sweep + rng.uniform(-0.17, 0.30)),
                 rng.uniform(-1.84, -0.80), rng.uniform(0.08, 1.20)],
            ])
            durations = rng.uniform([0.32, 0.47, 0.33], [0.63, 0.85, 0.67])
            if self.active_joints == 5:
                points = np.column_stack((points, self.sample_wrist(rng)))
            action = np.r_[points.ravel(), durations]
            try:
                self.plan(action)
                return action
            except ValueError:
                continue

    def sample_wrist(self, rng):
        if self.active_joints != 5:
            raise ValueError("wrist waypoints require five active joints")
        windup, swing = rng.uniform(-0.68, 0.68, size=(2, 2))
        offsets = np.stack((0.65 * windup, swing, 0.8 * swing + 0.2 * windup))
        return self.home[3:] + offsets


def resample(times, points, count=64):
    return np.column_stack([np.interp(np.linspace(times[0], times[-1], count),
                                     times, axis) for axis in points.T])


def lift_action(action, active_joints, home):
    """Widen a 3-joint action to ``active_joints`` by inserting wrist waypoints.

    The raw rollout library is 12-D (3 joints). Part 2 and the 5-joint Part 1
    line need 18-D actions, so the wrist waypoints are inserted at the home
    posture. The caller can perturb them afterwards; keeping them at home is a
    valid, in-bounds starting point.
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


def goal_error(trajectory, goal):
    difference = np.asarray(goal) - trajectory
    squared = np.einsum("ij,ij->i", difference, difference)
    nearest = squared.argmin()
    return float(np.sqrt(squared[nearest])), difference[nearest]


def nearest_frame(trajectory, goal):
    """Index and distance of the closest recorded tip position."""
    difference = np.asarray(goal) - np.asarray(trajectory)
    distance = np.linalg.norm(difference, axis=-1)
    frame = int(distance.argmin())
    return frame, float(distance[frame])


def tip_speed(trajectory, frame, period):
    """Finite-difference tip speed at a recorded frame (m/s)."""
    tip = np.asarray(trajectory)
    previous = max(frame - 1, 0)
    return float(np.linalg.norm(tip[frame] - tip[previous]) / period)


def measure(result, goal, threshold):
    """Score one rollout: hit flag, closest distance, error vector and tip state.

    Shared by both method lines so evaluation cannot drift between them.
    """
    tip = result["tip_trajectory"]
    times = result["times"]
    frame, distance = nearest_frame(tip, goal)
    period = float(times[1] - times[0])
    return {"success": distance <= threshold, "cost": distance, "distance_m": distance,
            "error_vector": (np.asarray(goal) - tip[frame]).tolist(), "frame": frame,
            "phase": float(times[frame] / times[-1]), "velocity": tip[frame] - tip[max(frame - 1, 0)],
            "speed_m_s": tip_speed(tip, frame, period)}
