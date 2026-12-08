import numpy as np
import pytest

from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    ROBOT_MOTION_RADIUS_M,
    ObstacleSpec,
    compute_robot_motion_radius,
    load_obstacle_scenes,
    rope_obstacle_clearance,
    scene_min_base_distance,
    surface_distance_points,
    trajectory_robot_clearance,
    validate_obstacle_clearance,
)
from envs.rope_env import RopeEnv


EXPECTED_SCENES = (
    "front_blocking",
    "interference_below",
    "interference_above",
    "interference_left",
    "interference_right",
    "interference_above_below",
)


def test_robot_motion_radius_bound():
    env = RopeEnv()
    measured = compute_robot_motion_radius(env, restarts=12, seed=0)
    assert measured <= ROBOT_MOTION_RADIUS_M + 1e-3


def test_clearance_validator_rejects_near_or_inside_robot_radius():
    base = (0.0, 0.0, 1.7)
    too_close = [
        ObstacleSpec.from_entry((0.08, (0.0, 1.65, 1.7))),
        ObstacleSpec.from_entry({"type": "box", "pos": [0.0, 1.98, 1.7], "size": [0.1, 0.14, 0.2]}),
        ObstacleSpec.from_entry({"type": "capsule", "size": 0.04, "fromto": [-0.1, 1.88, 1.7, 0.1, 1.88, 1.7]}),
        ObstacleSpec.from_entry({"type": "cylinder", "size": [0.08, 0.3], "pos": [0.0, 1.92, 1.7]}),
    ]
    for spec in too_close:
        with pytest.raises(ValueError, match="minimum safe base radius"):
            validate_obstacle_clearance([spec], base_pos=base)

    safe_box = ObstacleSpec.from_entry({"type": "box", "pos": [0.0, 2.08, 1.7], "size": [0.1, 0.12, 0.2]})
    assert validate_obstacle_clearance([safe_box], base_pos=base) >= DEFAULT_MIN_SURFACE_RADIUS_M


def test_obstacle_scene_catalog_and_safety_margins():
    scenes = load_obstacle_scenes()
    assert tuple(scenes.keys()) == EXPECTED_SCENES
    categories = {s.category for s in scenes.values()}
    assert categories == {"front_blocking", "directional_interference"}
    inter_subs = {s.subcategory for s in scenes.values() if s.category == "directional_interference"}
    assert inter_subs == {"below", "above", "left", "right", "above_below"}

    base = (0.0, 0.0, 1.7)
    for scene in scenes.values():
        assert scene_min_base_distance(scene.obstacles, base) >= 1.92


@pytest.mark.parametrize("scene_name", EXPECTED_SCENES)
def test_obstacle_scenes_physics_and_behaviors(scene_name):
    scenes = load_obstacle_scenes()
    scene = scenes[scene_name]
    assert scene.action is not None
    env = RopeEnv(obstacles=scene.obstacles)
    goal = np.asarray(scene.goal, dtype=float)
    env.reset(goal)
    res = env.execute(scene.action, record_full=True, collision_substeps=True)
    assert res["valid"]
    assert not res["arm_obstacle_collision"]

    arm_clr = trajectory_robot_clearance(env, res["joint_trajectory"][:, :5])
    assert arm_clr >= 0.30

    dists = np.linalg.norm(res["tip_trajectory"] - goal, axis=1)
    hit_tick = int(np.argmin(dists))
    hit_dist = float(dists[hit_tick])
    hit_time = float(res["times"][hit_tick])
    assert hit_dist <= 0.05

    contact_time = res["first_obstacle_contact_s"]
    assert res["obstacle_collision"] == (contact_time is not None)
    if scene.expect_obstacle_collision:
        assert res["obstacle_collision"]
        assert contact_time is not None and contact_time < hit_time
    else:
        assert not res["obstacle_collision"]
    if scene_name == "interference_above_below":
        win = res["rope_trajectory"][max(0, hit_tick - 10):min(len(res["times"]), hit_tick + 5)]
        assert float(np.ptp(win[:, :, 0])) > float(np.ptp(win[:, :, 2]))


def test_vectorized_surface_distance_matches_scalar():
    """The vectorized clearance path must agree with the scalar one for every shape."""
    rng = np.random.default_rng(5)
    specs = [
        ObstacleSpec(shape="box", size=(0.1, 0.12, 0.9), pos=(-0.6, 2.1, 0.9)),
        ObstacleSpec(shape="box", size=(0.2, 0.1, 0.3), pos=(0.5, 2.2, 0.6),
                     euler=(10.0, 20.0, 30.0)),
        ObstacleSpec(shape="sphere", size=(0.2,), pos=(0.3, 2.0, 1.4)),
        ObstacleSpec(shape="capsule", size=(0.05, 0.4), pos=(0.1, 2.2, 1.2)),
        ObstacleSpec(shape="cylinder", size=(0.08, 0.3), pos=(-0.2, 2.3, 1.1)),
    ]
    pts = rng.uniform([-0.8, 1.7, 0.2], [0.8, 2.6, 1.9], size=(300, 3))
    for spec in specs:
        scalar = np.array([spec.surface_distance(p) for p in pts])
        np.testing.assert_allclose(surface_distance_points(spec, pts), scalar, atol=1e-12)
    scalar_min = min(spec.surface_distance(p) for spec in specs for p in pts)
    assert np.isclose(rope_obstacle_clearance(specs, pts), scalar_min, atol=1e-12)
    assert rope_obstacle_clearance((), pts) == float("inf")
