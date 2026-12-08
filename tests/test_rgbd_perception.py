"""Tests for the 4-camera RGB-D rig, point-cloud AABB perception, and slot encoding."""

import numpy as np
import mujoco as mj
import pytest

from envs.obstacles import ObstacleSpec, load_obstacle_scenes
from envs.rgbd_perception import (
    DEFAULT_INFLATE_M,
    OBSTACLE_SLOT_DIM,
    RGBD_CAMERAS,
    ObstacleBox,
    capture_rgbd_views,
    detect_obstacle_boxes,
    encode_obstacle_slots,
    get_empty_background,
    obstacle_specs_to_boxes,
    perceive_obstacle_slots,
    perceive_scene,
)
from envs.rope_env import RopeEnv


EXPECTED_CAMERA_POSES = {
    "rgbd_front_left": np.array([-1.65, 0.35, 1.32]),
    "rgbd_front_right": np.array([1.65, 0.35, 1.32]),
    "rgbd_rear_left": np.array([-1.55, 3.65, 1.32]),
    "rgbd_rear_right": np.array([1.55, 3.65, 1.32]),
}
EXPECTED_LOOKAT = np.array([0.0, 2.05, 1.32])


def _match_boxes_to_gt(detected, gt_boxes):
    """Greedily pair each detected box with its nearest GT box by center distance."""
    assert len(detected) == len(gt_boxes)
    remaining = list(gt_boxes)
    pairs = []
    for box in detected:
        best_i = min(range(len(remaining)), key=lambda i: float(np.linalg.norm(box.center - remaining[i].center)))
        pairs.append((box, remaining.pop(best_i)))
    return pairs


def test_scene_xml_cameras_and_cyclops_rig():
    env = RopeEnv(visual=True)
    assert mj.mj_id2name(env.model, mj.mjtObj.mjOBJ_CAMERA, 0) == "overview"
    _, frames = capture_rgbd_views(env)
    assert len(frames) == 4
    for frame in frames:
        expected_pos = EXPECTED_CAMERA_POSES[frame.name]
        expected_fwd = EXPECTED_LOOKAT - expected_pos
        expected_fwd /= np.linalg.norm(expected_fwd)
        np.testing.assert_allclose(frame.pos, expected_pos, atol=1e-5)
        np.testing.assert_allclose(frame.forward, expected_fwd, atol=1e-5)
        np.testing.assert_allclose(frame.up, [0.0, 0.0, 1.0], atol=1e-5)
        assert np.isclose(frame.fovy, 62.0)

    # Confirm stereo eyes differ while cyclops midpoint equals cam_xpos.
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    with mj.Renderer(env.model, height=240, width=320) as renderer:
        for cname in RGBD_CAMERAS:
            cid = mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_CAMERA, cname)
            renderer.update_scene(env.data, camera=cname, scene_option=opt)
            c0, c1 = renderer.scene.camera[0], renderer.scene.camera[1]
            assert np.linalg.norm(np.asarray(c0.pos) - np.asarray(c1.pos)) > 0.05
            mid = 0.5 * (np.asarray(c0.pos) + np.asarray(c1.pos))
            np.testing.assert_allclose(mid, env.data.cam_xpos[cid], atol=1e-5)


def test_empty_scene_goal_marker_hidden_and_background_cached():
    bg_first = get_empty_background(visual=True)
    bg_second = get_empty_background(visual=True)
    assert bg_first is bg_second

    roi_goal = np.array([0.0, 2.05, 1.40], dtype=float)
    for visual in (True, False):
        env = RopeEnv(visual=visual, obstacles=())
        env.reset(roi_goal)
        result = perceive_scene(env)
        assert len(result.raw_boxes) == 0
        assert len(result.boxes) == 0
        assert len(result.points) == 0
        np.testing.assert_allclose(env.data.mocap_pos[0], roi_goal, atol=1e-6)


@pytest.mark.parametrize(
    "scene_name",
    (
        "front_blocking",
        "interference_below",
        "interference_above",
        "interference_left",
        "interference_right",
        "interference_above_below",
    ),
)
def test_obstacles_yaml_scenes_aabb_accuracy(scene_name):
    scene = load_obstacle_scenes()[scene_name]
    env = RopeEnv(visual=False, obstacles=scene.obstacles)
    env.reset(scene.goal)

    result = perceive_scene(
        env,
        inflate_m=DEFAULT_INFLATE_M,
        allow_contact=scene.expect_obstacle_collision,
    )
    gt_raw = obstacle_specs_to_boxes(scene.obstacles, inflate_m=0.0)
    gt_inflated = obstacle_specs_to_boxes(
        scene.obstacles,
        inflate_m=DEFAULT_INFLATE_M,
        allow_contact=float(scene.expect_obstacle_collision),
    )

    assert len(result.raw_boxes) == len(gt_raw)
    assert len(result.boxes) == len(gt_inflated)

    for raw_box, gt_box in _match_boxes_to_gt(result.raw_boxes, gt_raw):
        err_min = np.abs(np.asarray(raw_box.p_min) - np.asarray(gt_box.p_min))
        err_max = np.abs(np.asarray(raw_box.p_max) - np.asarray(gt_box.p_max))
        assert float(max(err_min.max(), err_max.max())) <= 0.008

    for inf_box, gt_box in _match_boxes_to_gt(result.boxes, gt_inflated):
        err_min = np.abs(np.asarray(inf_box.p_min) - np.asarray(gt_box.p_min))
        err_max = np.abs(np.asarray(inf_box.p_max) - np.asarray(gt_box.p_max))
        assert float(max(err_min.max(), err_max.max())) <= 0.008
        if gt_box.p_min[2] == 0.0:
            assert inf_box.p_min[2] == 0.0

    slots = perceive_obstacle_slots(
        env,
        scene.goal,
        allow_contact=float(scene.expect_obstacle_collision),
    )
    assert slots.shape == (4, OBSTACLE_SLOT_DIM)
    assert slots.dtype == np.float32
    n_obs = len(scene.obstacles)
    np.testing.assert_array_equal(slots[:n_obs, 0], np.ones(n_obs, dtype=np.float32))
    np.testing.assert_array_equal(
        slots[:n_obs, 10],
        np.full(n_obs, float(scene.expect_obstacle_collision), dtype=np.float32),
    )
    np.testing.assert_array_equal(slots[n_obs:], np.zeros((4 - n_obs, OBSTACLE_SLOT_DIM), dtype=np.float32))


def test_non_box_shapes_and_slot_truncation():
    specs = [
        ObstacleSpec.from_entry({"type": "sphere", "pos": [-0.30, 2.05, 1.45], "size": 0.14}),
        ObstacleSpec.from_entry({"type": "cylinder", "pos": [0.32, 2.05, 0.70], "size": [0.10, 0.70]}),
        ObstacleSpec.from_entry({"type": "capsule", "size": 0.06, "fromto": [-0.25, 1.98, 0.35, 0.25, 2.18, 0.60]}),
        ObstacleSpec.from_entry({"type": "box", "pos": [0.0, 2.08, 2.05], "size": [0.35, 0.10, 0.12]}),
        ObstacleSpec.from_entry({"type": "sphere", "pos": [0.0, 2.10, 1.45], "size": 0.06}),
    ]
    env = RopeEnv(visual=False, obstacles=specs)
    boxes = detect_obstacle_boxes(env, inflate_m=0.0, max_slots=4)
    assert len(boxes) == 4
    counts = [b.num_points for b in boxes]
    assert counts == sorted(counts, reverse=True)

    # Check single sphere, cylinder, diagonal capsule, and box individually for tight GT AABB match.
    for single in (specs[0], specs[1], specs[2], specs[3]):
        single_env = RopeEnv(visual=False, obstacles=[single])
        det = detect_obstacle_boxes(single_env, inflate_m=0.0)
        assert len(det) == 1
        gt = obstacle_specs_to_boxes([single], inflate_m=0.0)[0]
        # Curved undersides low below camera z=1.32 can lose ~16 mm tangent grazing before +4 cm inflation.
        assert float(np.max(np.abs(np.asarray(det[0].p_min) - np.asarray(gt.p_min)))) <= 0.020
        assert float(np.max(np.abs(np.asarray(det[0].p_max) - np.asarray(gt.p_max)))) <= 0.020
        inf = det[0].inflated(DEFAULT_INFLATE_M, floor_z=0.0)
        assert np.all(np.asarray(inf.p_min) <= np.asarray(gt.p_min) + 1e-6)
        assert np.all(np.asarray(inf.p_max) >= np.asarray(gt.p_max) - 1e-6)


def test_encode_obstacle_slots_pure_numpy_contract():
    goal_3d = np.array([-0.10, 2.25, 1.30], dtype=float)
    goal_5d = np.array([-0.10, 2.25, 1.30, 0.6, 0.8], dtype=float)
    base_pos = (0.0, 0.0, 1.7)

    empty = encode_obstacle_slots([], goal_5d, base_pos=base_pos, max_slots=4, allow_contact=1.0)
    assert empty.shape == (4, 11)
    assert empty.dtype == np.float32
    np.testing.assert_array_equal(empty, np.zeros((4, 11), dtype=np.float32))

    b0 = ObstacleBox(p_min=(-0.20, 1.90, 0.00), p_max=(0.20, 2.10, 2.40), allow_contact=1.0)
    b1 = (np.array([0.40, 1.95, 1.00]), np.array([0.60, 2.15, 1.80]))
    slots_3d = encode_obstacle_slots([b0, b1], goal_3d, base_pos=base_pos, max_slots=4)
    slots_5d = encode_obstacle_slots([b0, b1], goal_5d, base_pos=base_pos, max_slots=4)
    np.testing.assert_array_equal(slots_3d, slots_5d)

    # Slot 0: center = (0.0, 2.0, 1.2), half = (0.2, 0.1, 1.2)
    np.testing.assert_allclose(
        slots_3d[0],
        [1.0, 0.0, 2.0, -0.5, 0.2, 0.1, 1.2, -0.10, 0.25, 0.10, 1.0],
        atol=1e-6,
    )
    # Slot 1: center = (0.5, 2.05, 1.4), half = (0.1, 0.1, 0.4), allow_contact default 0
    np.testing.assert_allclose(
        slots_3d[1],
        [1.0, 0.5, 2.05, -0.3, 0.1, 0.1, 0.4, -0.60, 0.20, -0.10, 0.0],
        atol=1e-6,
    )
    np.testing.assert_array_equal(slots_3d[2:], np.zeros((2, 11), dtype=np.float32))

    # Per-box allow_contact sequence override.
    slots_override = encode_obstacle_slots([b0, b1], goal_3d, allow_contact=[0.0, 1.0])
    assert slots_override[0, 10] == 0.0
    assert slots_override[1, 10] == 1.0
    assert np.all(slots_override[2:] == 0.0)
