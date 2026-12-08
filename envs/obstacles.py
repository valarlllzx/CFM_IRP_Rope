"""Obstacle specifications, kinematic safety-radius checks, and named scene loading."""

from dataclasses import dataclass, field
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from envs.config import ROOT, config


# Worst-case Euclidean distance from wall base_pos to the 0.65 m stick tip
# (including stick_radius = 0.010 m) over all ActionSpace joint limits.
ROBOT_MOTION_RADIUS_M = 1.756
DEFAULT_MIN_SAFETY_MARGIN_M = 0.16
DEFAULT_MIN_SURFACE_RADIUS_M = ROBOT_MOTION_RADIUS_M + DEFAULT_MIN_SAFETY_MARGIN_M


def _format_floats(values):
    return " ".join(f"{float(v):g}" for v in values)


def _segment_endpoints(spec):
    if spec.fromto is not None:
        arr = np.asarray(spec.fromto, dtype=float)
        return arr[:3], arr[3:]
    center = np.asarray(spec.pos, dtype=float)
    half = float(spec.size[1])
    axis = np.array([0.0, 0.0, half])
    if spec.euler is not None:
        axis = Rotation.from_euler("xyz", spec.euler, degrees=True).apply(axis)
    return center - axis, center + axis


@dataclass(frozen=True)
class ObstacleSpec:
    """Single rigid static MuJoCo obstacle geom in world coordinates (SI units)."""

    shape: str
    size: tuple[float, ...]
    pos: tuple[float, float, float] | None = None
    fromto: tuple[float, float, float, float, float, float] | None = None
    euler: tuple[float, float, float] | None = None
    rgba: tuple[float, float, float, float] = (0.85, 0.45, 0.20, 1.0)
    label: str = ""

    def __post_init__(self):
        if self.shape not in ("sphere", "capsule", "cylinder", "box"):
            raise ValueError(f"unsupported obstacle shape: {self.shape}")
        if self.shape in ("sphere", "box") and self.pos is None:
            raise ValueError(f"{self.shape} obstacle requires pos")
        if self.shape in ("capsule", "cylinder") and self.fromto is None and self.pos is None:
            raise ValueError(f"{self.shape} obstacle requires fromto or pos")

    @classmethod
    def from_entry(cls, entry):
        """Parse legacy (radius, pos) tuple, dict config, or ObstacleSpec uniformly."""
        if isinstance(entry, cls):
            return entry
        if isinstance(entry, dict):
            shape = str(entry.get("type", entry.get("shape", "sphere")))
            raw_size = entry["size"]
            size = (float(raw_size),) if np.ndim(raw_size) == 0 else tuple(float(x) for x in raw_size)
            pos = tuple(float(x) for x in entry["pos"]) if "pos" in entry and entry["pos"] is not None else None
            fromto = tuple(float(x) for x in entry["fromto"]) if "fromto" in entry and entry["fromto"] is not None else None
            euler = tuple(float(x) for x in entry["euler"]) if "euler" in entry and entry["euler"] is not None else None
            rgba = tuple(float(x) for x in entry.get("rgba", (0.85, 0.45, 0.20, 1.0)))
            return cls(shape=shape, size=size, pos=pos, fromto=fromto, euler=euler,
                       rgba=rgba, label=str(entry.get("label", "")))
        radius, position = entry
        return cls(shape="sphere", size=(float(radius),), pos=tuple(float(x) for x in position))

    def to_mj_attrib(self, index):
        """Return MuJoCo worldbody <geom> attribute dictionary."""
        attrs = {
            "name": f"obstacle_{index}",
            "type": self.shape,
            "size": _format_floats(self.size),
            "rgba": _format_floats(self.rgba),
            "contype": "1",
            "conaffinity": "1",
            "condim": "3",
        }
        if self.pos is not None:
            attrs["pos"] = _format_floats(self.pos)
        if self.fromto is not None:
            attrs["fromto"] = _format_floats(self.fromto)
        if self.euler is not None:
            attrs["euler"] = _format_floats(self.euler)
        return attrs

    def surface_distance(self, point):
        """Signed distance (m) from a 3D point to this obstacle's outer surface."""
        p = np.asarray(point, dtype=float)
        if self.shape == "sphere":
            return float(np.linalg.norm(p - np.asarray(self.pos, dtype=float)) - self.size[0])
        if self.shape == "box":
            center = np.asarray(self.pos, dtype=float)
            half = np.asarray(self.size, dtype=float)
            local = p - center
            if self.euler is not None:
                local = Rotation.from_euler("xyz", self.euler, degrees=True).inv().apply(local)
            delta = np.abs(local) - half
            outside = np.linalg.norm(np.maximum(delta, 0.0))
            inside = float(min(max(delta), 0.0))
            return float(outside + inside)
        a, b = _segment_endpoints(self)
        ab = b - a
        ab_norm = float(np.linalg.norm(ab))
        radius = float(self.size[0])
        if ab_norm <= 1e-12:
            return float(np.linalg.norm(p - a) - radius)
        if self.shape == "capsule":
            u = np.clip(float(np.dot(p - a, ab)) / (ab_norm ** 2), 0.0, 1.0)
            return float(np.linalg.norm(p - (a + u * ab)) - radius)
        # Finite cylinder around axis a->b.
        mid = 0.5 * (a + b)
        axis = ab / ab_norm
        half_len = 0.5 * ab_norm
        rel = p - mid
        axial = abs(float(np.dot(rel, axis))) - half_len
        radial = float(np.linalg.norm(rel - float(np.dot(rel, axis)) * axis)) - radius
        return float(math.hypot(max(axial, 0.0), max(radial, 0.0)) + min(max(axial, radial), 0.0))


@dataclass(frozen=True)
class ObstacleScene:
    """Named obstacle evaluation/demo scene with validated robot clearance."""

    name: str
    category: str
    subcategory: str
    title: str
    description: str
    goal: tuple[float, ...]
    obstacles: tuple[ObstacleSpec, ...]
    action: tuple[float, ...] | None = None
    expect_obstacle_collision: bool = False
    camera: dict = field(default_factory=dict)


def scene_min_base_distance(obstacles, base_pos=(0.0, 0.0, 1.7)):
    """Minimum distance (m) from robot base to any obstacle surface."""
    specs = [ObstacleSpec.from_entry(item) for item in obstacles]
    if not specs:
        return math.inf
    base = np.asarray(base_pos, dtype=float)
    return min(spec.surface_distance(base) for spec in specs)


def validate_obstacle_clearance(obstacles, base_pos=(0.0, 0.0, 1.7),
                                min_radius_m=DEFAULT_MIN_SURFACE_RADIUS_M):
    """Ensure every obstacle surface lies strictly outside the robot+stick motion radius."""
    specs = [ObstacleSpec.from_entry(item) for item in obstacles]
    base = np.asarray(base_pos, dtype=float)
    min_dist = math.inf
    for idx, spec in enumerate(specs):
        dist = spec.surface_distance(base)
        min_dist = min(min_dist, dist)
        if dist < min_radius_m - 1e-9:
            raise ValueError(
                f"obstacle_{idx} ({spec.label or spec.shape}) surface distance {dist:.3f} m "
                f"violates minimum safe base radius {min_radius_m:.3f} m "
                f"(robot+stick max reach {ROBOT_MOTION_RADIUS_M:.3f} m)"
            )
    return float(min_dist)


def compute_robot_motion_radius(env, restarts=16, seed=0):
    """Numerically verify maximum base-to-stick-tip radius across legal joint bounds."""
    from envs.kinematics import Kinematics

    kin = Kinematics(env)
    base = np.asarray(env.settings["base_pos"], dtype=float)
    bounds = list(zip(env.space.lower, env.space.upper))
    rng = np.random.default_rng(seed)
    stick_r = float(env.settings.get("stick_radius", 0.010))
    best = 0.0
    for _ in range(restarts):
        q0 = rng.uniform(env.space.lower, env.space.upper)
        res = minimize(lambda q: -np.linalg.norm(kin.forward(q) - base), q0, bounds=bounds, method="L-BFGS-B")
        best = max(best, float(-res.fun) + stick_r)
    return best


def trajectory_robot_clearance(env, joint_trajectory):
    """Minimum MuJoCo surface distance (m) between all robot/stick geoms and all obstacles."""
    if not len(env.obstacle_ids) or not len(env.robot_geom_ids):
        return math.inf
    data = mj.MjData(env.model)
    min_dist = math.inf
    for q in np.asarray(joint_trajectory, dtype=float):
        data.qpos[env.robot.qpos[:len(q)]] = q
        mj.mj_kinematics(env.model, data)
        for rg in env.robot_geom_ids:
            for og in env.obstacle_ids:
                dist = mj.mj_geomDistance(env.model, data, int(rg), int(og), 5.0, None)
                if dist < min_dist:
                    min_dist = float(dist)
    return float(min_dist)


def surface_distance_points(spec, points):
    """Signed distance (m) from each 3D point to this obstacle's outer surface (vectorized)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if spec.shape == "sphere":
        return np.linalg.norm(pts - np.asarray(spec.pos, dtype=float), axis=1) - spec.size[0]
    if spec.shape == "box":
        center = np.asarray(spec.pos, dtype=float)
        half = np.asarray(spec.size, dtype=float)
        local = pts - center
        if spec.euler is not None:
            local = Rotation.from_euler("xyz", spec.euler, degrees=True).inv().apply(local)
        delta = np.abs(local) - half
        outside = np.linalg.norm(np.maximum(delta, 0.0), axis=1)
        inside = np.minimum(delta.max(axis=1), 0.0)
        return outside + inside
    a, b = _segment_endpoints(spec)
    ab = b - a
    ab_norm = float(np.linalg.norm(ab))
    radius = float(spec.size[0])
    if ab_norm <= 1e-12:
        return np.linalg.norm(pts - a, axis=1) - radius
    axis = ab / ab_norm
    if spec.shape == "capsule":
        u = np.clip(((pts - a) @ ab) / (ab_norm ** 2), 0.0, 1.0)
        return np.linalg.norm(pts - (a + u[:, None] * ab), axis=1) - radius
    # Finite cylinder around axis a->b.
    mid = 0.5 * (a + b)
    rel = pts - mid
    axial = np.abs(rel @ axis) - 0.5 * ab_norm
    radial = np.linalg.norm(rel - (rel @ axis)[:, None] * axis, axis=1) - radius
    return np.hypot(np.maximum(axial, 0.0), np.maximum(radial, 0.0)) + np.minimum(
        np.maximum(axial, radial), 0.0)


def rope_obstacle_clearance(obstacles, rope_trajectory):
    """Minimum distance (m) from any rope vertex across a rollout to any obstacle surface."""
    specs = [ObstacleSpec.from_entry(item) for item in obstacles]
    if not specs:
        return math.inf
    pts = np.asarray(rope_trajectory, dtype=float).reshape(-1, 3)
    if not len(pts):
        return math.inf
    return float(min(surface_distance_points(spec, pts).min() for spec in specs))


def load_obstacle_scenes(path=None, *, min_radius_m=DEFAULT_MIN_SURFACE_RADIUS_M):
    """Load and clearance-validate named obstacle scenes from configs/obstacles.yaml."""
    if path is None:
        raw = config("obstacles")
    else:
        import yaml
        with Path(path).open(encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    base_pos = tuple(config("env").get("base_pos", [0.0, 0.0, 1.7]))
    scenes = {}
    for name, entry in raw.get("scenes", {}).items():
        obstacles = tuple(ObstacleSpec.from_entry(item) for item in entry["obstacles"])
        validate_obstacle_clearance(obstacles, base_pos=base_pos, min_radius_m=min_radius_m)
        action = tuple(float(x) for x in entry["action"]) if entry.get("action") is not None else None
        scenes[name] = ObstacleScene(
            name=name,
            category=str(entry["category"]),
            subcategory=str(entry.get("subcategory", "")),
            title=str(entry.get("title", name)),
            description=str(entry.get("description", "")),
            goal=tuple(float(x) for x in entry["goal"]),
            obstacles=obstacles,
            action=action,
            expect_obstacle_collision=bool(entry.get("expect_obstacle_collision", False)),
            camera=dict(entry.get("camera", {})),
        )
    return scenes


def get_obstacle_scene(name, path=None):
    """Return a single validated ObstacleScene by name."""
    scenes = load_obstacle_scenes(path)
    if name not in scenes:
        raise KeyError(f"unknown obstacle scene '{name}'; available: {', '.join(scenes)}")
    return scenes[name]
