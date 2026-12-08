"""Randomized obstacle scenes shared by dataset builders and perception audits.

Scenes are generated *independently of any swing*, so a single scene yields many
(hindsight goal, action) labels from different swings. That is what gives the
conditional flow model a genuine distribution to learn instead of a delta.

The geometry mirrors ``scripts.evaluate_obstacles.generate_random_obstacle_scenes``
so training and evaluation draw from the same family, but the sampler here is
parameterised by spatial split and seeded independently.
"""

import numpy as np

from datasets.build_workspace import region_mask
from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    ObstacleSpec,
    validate_obstacle_clearance,
)
from envs.trajectory import workspace_cone_mask


KINDS = ("clear", "front_wall", "below", "above", "left", "right", "slot", "corridor")
KIND_WEIGHTS = np.array([0.22, 0.10, 0.13, 0.13, 0.12, 0.12, 0.09, 0.09])

# Goal box: the cone plus a height band where a 0.6-1.0 m whip actually arrives.
GOAL_X = (-0.42, 0.42)
GOAL_Y = (1.97, 2.24)
GOAL_Z = (1.02, 1.95)

MIN_GOAL_CLEARANCE_M = 0.04
ROI_BOUNDS = ((-1.60, 1.60), (1.55, 3.10), (0.0, 2.75))


def sample_goal(rng, split, ds_cfg, env_cfg, *, attempts=8192):
    """Sample a goal position inside the workspace cone and the ``split`` region."""
    for _ in range(attempts):
        point = np.array([
            rng.uniform(*GOAL_X),
            rng.uniform(*GOAL_Y),
            rng.uniform(*GOAL_Z),
        ])
        if not workspace_cone_mask(point[None], env_cfg)[0]:
            continue
        if not region_mask(point[None], split, ds_cfg)[0]:
            continue
        return point
    raise RuntimeError(f"could not sample a {split} goal inside the workspace cone")


def _in_roi(spec):
    center = np.asarray(spec.pos if spec.pos is not None else spec.fromto[:3], dtype=float)
    half = np.asarray(spec.size, dtype=float)
    if spec.shape in ("capsule", "cylinder") and spec.fromto is not None:
        arr = np.asarray(spec.fromto, dtype=float)
        center = 0.5 * (arr[:3] + arr[3:])
        half = 0.5 * np.abs(arr[3:] - arr[:3]) + spec.size[0]
    lo = center - half
    hi = center + half
    return bool(np.all(lo >= np.array([b[0] for b in ROI_BOUNDS]) - 0.25)
                and np.all(hi <= np.array([b[1] for b in ROI_BOUNDS]) + 0.25))


def _obstacles_for(kind, goal, rng):
    """Build the obstacle tuple for ``kind`` relative to a sampled goal."""
    gx, gy, gz = (float(v) for v in goal)
    if kind == "clear":
        return []
    if kind == "front_wall":
        hx = float(rng.uniform(0.10, 0.18))
        hy = float(rng.uniform(0.05, 0.09))
        hz = float(rng.uniform(1.00, 1.24))
        wy = gy - hy - float(rng.uniform(0.14, 0.28))
        wx = gx + float(rng.uniform(-0.12, 0.12))
        return [ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(wx, wy, hz),
                             label="train_front_wall")]
    if kind == "below":
        hz = float(rng.uniform(0.32, 0.50))
        return [ObstacleSpec(
            shape="box",
            size=(float(rng.uniform(0.32, 0.52)), float(rng.uniform(0.10, 0.16)), hz),
            pos=(gx + float(rng.uniform(-0.08, 0.08)), gy - float(rng.uniform(0.03, 0.08)), hz),
            label="train_below_block",
        )]
    if kind == "above":
        hz = float(rng.uniform(0.10, 0.15))
        cz = gz + float(rng.uniform(0.28, 0.45)) + hz
        return [ObstacleSpec(
            shape="box",
            size=(float(rng.uniform(0.35, 0.55)), float(rng.uniform(0.10, 0.16)), hz),
            pos=(gx + float(rng.uniform(-0.08, 0.08)), gy - float(rng.uniform(0.03, 0.08)), cz),
            label="train_above_beam",
        )]
    if kind in ("left", "right"):
        side = -1.0 if kind == "left" else 1.0
        hx = float(rng.uniform(0.10, 0.15))
        hz = float(rng.uniform(0.95, 1.15))
        cx = gx + side * (hx + float(rng.uniform(0.22, 0.38)))
        return [ObstacleSpec(
            shape="box",
            size=(hx, float(rng.uniform(0.10, 0.16)), hz),
            pos=(cx, gy - float(rng.uniform(0.03, 0.08)), hz),
            label=f"train_{kind}_column",
        )]
    if kind == "slot":
        slot_half = float(rng.uniform(0.28, 0.40))
        low_top = gz - slot_half
        high_bot = gz + slot_half
        low_hz = 0.5 * low_top
        high_hz = float(rng.uniform(0.14, 0.22))
        hx = float(rng.uniform(0.45, 0.65))
        hy = float(rng.uniform(0.11, 0.16))
        cy = gy - float(rng.uniform(0.01, 0.06))
        return [
            ObstacleSpec(shape="box", size=(hx, hy, low_hz), pos=(gx, cy, low_hz),
                         label="train_slot_low"),
            ObstacleSpec(shape="box", size=(hx, hy, high_hz), pos=(gx, cy, high_bot + high_hz),
                         label="train_slot_high"),
        ]
    # corridor
    corridor_half = float(rng.uniform(0.25, 0.40))
    hx = float(rng.uniform(0.10, 0.14))
    hy = float(rng.uniform(0.10, 0.16))
    hz = float(rng.uniform(0.95, 1.15))
    cy = gy - float(rng.uniform(0.02, 0.06))
    return [
        ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(gx - corridor_half - hx, cy, hz),
                     label="train_corr_left"),
        ObstacleSpec(shape="box", size=(hx, hy, hz), pos=(gx + corridor_half + hx, cy, hz),
                     label="train_corr_right"),
    ]


def sample_scene(rng, split, ds_cfg, env_cfg, *, kind=None, max_attempts=64):
    """Sample one clearance-validated scene, or ``None`` if all attempts fail."""
    base_pos = tuple(env_cfg.get("base_pos", (0.0, 0.0, 1.7)))
    for _ in range(max_attempts):
        goal = sample_goal(rng, split, ds_cfg, env_cfg)
        chosen = kind or str(rng.choice(KINDS, p=KIND_WEIGHTS / KIND_WEIGHTS.sum()))
        obstacles = _obstacles_for(chosen, goal, rng)
        try:
            validate_obstacle_clearance(obstacles, base_pos=base_pos,
                                        min_radius_m=DEFAULT_MIN_SURFACE_RADIUS_M)
        except ValueError:
            continue
        if any(not _in_roi(spec) for spec in obstacles):
            continue
        if any(spec.surface_distance(goal) < MIN_GOAL_CLEARANCE_M for spec in obstacles):
            continue
        if chosen == "below" and goal[2] <= 2.0 * max(s.size[2] for s in obstacles) + 0.02:
            continue
        return {
            "goal": goal,
            "obstacles": tuple(obstacles),
            "allow_contact": chosen == "front_wall",
            "kind": chosen,
        }
    return None


def sample_scene_set(count, split, seed, ds_cfg, env_cfg, *, attempts_per_scene=64):
    """Sample ``count`` scenes, returning a list of scene dicts."""
    rng = np.random.default_rng(seed)
    scenes, tries = [], 0
    while len(scenes) < count and tries < count * 8:
        tries += 1
        scene = sample_scene(rng, split, ds_cfg, env_cfg, max_attempts=attempts_per_scene)
        if scene is not None:
            scenes.append(scene)
    if len(scenes) < count:
        raise RuntimeError(f"only sampled {len(scenes)}/{count} valid {split} scenes")
    return scenes
