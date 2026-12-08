"""Tests for randomized obstacle scenes and the obstacle-conditioned label builder."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from datasets.build_obstacle_dataset import (
    MAX_SLOTS,
    MIN_OBSTACLE_CLEARANCE_M,
    _entries,
    _swing_split_ids,
    build_labels,
)
from datasets.obstacle_scenes import KIND_WEIGHTS, KINDS, sample_scene, sample_scene_set
from envs.config import config
from envs.obstacles import (
    DEFAULT_MIN_SURFACE_RADIUS_M,
    ObstacleSpec,
    rope_obstacle_clearance,
    validate_obstacle_clearance,
)
from envs.rope_env import RopeEnv
from envs.trajectory import workspace_cone_mask
from scripts.search_obstacle_actions import sample_brisk_action


def test_every_scene_kind_is_valid_and_in_cone():
    ds_cfg, env_cfg = config("dataset"), config("env")
    base_pos = tuple(env_cfg["base_pos"])
    rng = np.random.default_rng(3)
    for kind in KINDS:
        scene = sample_scene(rng, "train", ds_cfg, env_cfg, kind=kind)
        assert scene is not None, kind
        assert scene["kind"] == kind
        assert workspace_cone_mask(np.asarray(scene["goal"])[None], env_cfg)[0]
        assert validate_obstacle_clearance(scene["obstacles"], base_pos=base_pos,
                                           min_radius_m=DEFAULT_MIN_SURFACE_RADIUS_M) >= DEFAULT_MIN_SURFACE_RADIUS_M
        assert scene["allow_contact"] == (kind == "front_wall")
        assert all(spec.surface_distance(scene["goal"]) >= 0.04 for spec in scene["obstacles"])


def test_scene_sampler_covers_all_kinds_and_splits():
    ds_cfg, env_cfg = config("dataset"), config("env")
    scenes = sample_scene_set(200, "train", 11, ds_cfg, env_cfg)
    kinds = {s["kind"] for s in scenes}
    assert {"clear", "front_wall", "below", "above", "slot", "corridor"} <= kinds
    assert len(scenes) == 200
    assert abs(KIND_WEIGHTS.sum() - 1.0) < 1e-9


def test_swing_split_ids_are_disjoint_and_cover():
    splits = _swing_split_ids(100, seed=7)
    assert not (splits["train"] & splits["val"])
    assert len(splits["train"]) + len(splits["val"]) == 100
    assert len(splits["val"]) == 15


def test_label_geometry_certificate_holds_on_replay(tmp_path):
    """Every emitted label must hit its goal and clear its obstacles on replay."""
    env = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8.0})
    ds_cfg, env_cfg = config("dataset"), config("env")
    rng = np.random.default_rng(21)

    # Collect a handful of real clean swings and write them in the stage-1 schema.
    rows = []
    while len(rows) < 6:
        action = sample_brisk_action(env.space, rng, use_sidearm=True)
        env.reset()
        res = env.execute(action, record_full=False, record_rope=True, collision_substeps=True)
        if not res["valid"]:
            continue
        tip = res["tip_trajectory"]
        period = float(res["times"][1] - res["times"][0])
        vel = np.diff(tip, axis=0, prepend=tip[:1]) / period
        rows.append((action, tip, vel, res["times"], res["rope_trajectory"][::2]))
    swings = tmp_path / "swings.h5"
    with h5py.File(swings, "w") as f:
        f.attrs["rope_stride"] = 2
        f.create_dataset("action", data=np.asarray([r[0] for r in rows], dtype=np.float32))
        for key, idx in (("tip", 1), ("vel", 2), ("times", 3)):
            arrays = [r[idx] for r in rows]
            f.create_dataset(key, data=np.concatenate(arrays))
            f.create_dataset(f"{key}_offsets", data=np.cumsum([0] + [len(a) for a in arrays]))
        ropes = [r[4] for r in rows]
        f.create_dataset("rope_nodes", data=np.concatenate(ropes))
        f.create_dataset("rope_offsets", data=np.cumsum([0] + [len(r) for r in ropes]))
        f.create_dataset("curvature_m_inv", data=np.full(len(rows), 4.0, dtype=np.float32))
        f.create_dataset("joint_margin", data=np.full(len(rows), 0.05, dtype=np.float32))
        f.create_dataset("peak_speed_m_s", data=np.full(len(rows), 4.0, dtype=np.float32))

    # Build scenes around the swings' own in-cone tip frames so labels exist.
    from datasets.build_workspace import region_mask
    scenes = tmp_path / "scenes.h5"
    goals, specs, allow, rgbd, oracle = [], [], [], [], []
    for tip in (r[1] for r in rows):
        speed = np.linalg.norm(np.diff(tip, axis=0, prepend=tip[:1]), axis=1) / env_cfg["control_dt"]
        frame = None
        for candidate in np.argsort(speed)[::-1]:
            point = tip[candidate]
            if (workspace_cone_mask(point[None], env_cfg)[0]
                    and region_mask(point[None], "train", ds_cfg)[0]):
                frame = int(candidate)
                break
        if frame is None:
            continue
        goals.append(tip[frame])
        specs.append(json.dumps([]))
        allow.append(0.0)
        rgbd.append(np.zeros((MAX_SLOTS, 11), dtype=np.float32))
        oracle.append(np.zeros((MAX_SLOTS, 11), dtype=np.float32))
    assert goals
    with h5py.File(scenes, "w") as f:
        f.create_dataset("goal", data=np.asarray(goals, dtype=np.float32))
        f.create_dataset("allow_contact", data=np.asarray(allow, dtype=np.float32))
        f.create_dataset("rgbd", data=np.asarray(rgbd, dtype=np.float32))
        f.create_dataset("oracle", data=np.asarray(oracle, dtype=np.float32))
        f.create_dataset("specs", data=np.asarray(specs, dtype=h5py.string_dtype()))

    out = tmp_path / "labels_train.h5"
    n = build_labels(swings, scenes, "train", out, max_per_scene=4, max_curvature=None, seed=0)
    assert n > 0
    with h5py.File(out) as f:
        group = f["train/A"]
        acts = group["action"][:]
        goals_out = group["goal"][:]
        assert group["obstacle"].shape[1:] == (MAX_SLOTS, 11)
        assert group["goal"].shape[1] == 5
    # Replay every label in the (empty) obstacle scene: distance must be within threshold.
    for action, goal in zip(acts, goals_out):
        env.reset(goal[:3])
        res = env.execute(action, record_full=True, collision_substeps=True)
        assert res["valid"]
        dist = np.linalg.norm(res["tip_trajectory"] - goal[:3], axis=1).min()
        assert dist <= ds_cfg["threshold"] + 1e-9


def test_label_clearance_rejects_touching_obstacle(tmp_path):
    """A swing whose rope passes through an obstacle must not be labelled for it."""
    env = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8.0})
    ds_cfg, env_cfg = config("dataset"), config("env")
    rng = np.random.default_rng(33)
    action = sample_brisk_action(env.space, rng, use_sidearm=True)
    env.reset()
    res = env.execute(action, record_full=False, record_rope=True, collision_substeps=True)
    assert res["valid"]
    tip = res["tip_trajectory"]
    period = float(res["times"][1] - res["times"][0])
    vel = np.diff(tip, axis=0, prepend=tip[:1]) / period
    rope = res["rope_trajectory"][::2]
    speed = np.linalg.norm(vel, axis=1)
    frame = None
    for candidate in np.argsort(speed)[::-1]:
        point = tip[candidate]
        if (workspace_cone_mask(point[None], env_cfg)[0]
                and region_mask(point[None], "train", ds_cfg)[0]):
            frame = int(candidate)
            break
    if frame is None:
        pytest.skip("sampled swing has no in-cone train-region tip frame")
    goal = tip[frame]

    # A box centred on a rope vertex of this swing: guaranteed contact.
    vertex = rope[len(rope) // 2, 10]
    blocker = ObstacleSpec(shape="box", size=(0.05, 0.05, 0.05), pos=tuple(vertex))
    assert rope_obstacle_clearance([blocker], rope) < MIN_OBSTACLE_CLEARANCE_M

    swings = tmp_path / "swings.h5"
    with h5py.File(swings, "w") as f:
        f.create_dataset("action", data=np.asarray([action], dtype=np.float32))
        f.create_dataset("tip", data=tip.astype(np.float32))
        f.create_dataset("tip_offsets", data=np.array([0, len(tip)]))
        f.create_dataset("vel", data=vel.astype(np.float32))
        f.create_dataset("vel_offsets", data=np.array([0, len(vel)]))
        f.create_dataset("times", data=res["times"].astype(np.float32))
        f.create_dataset("times_offsets", data=np.array([0, len(res["times"])]))
        f.create_dataset("rope_nodes", data=rope.astype(np.float32))
        f.create_dataset("rope_offsets", data=np.array([0, len(rope)]))
        f.create_dataset("curvature_m_inv", data=np.array([4.0], dtype=np.float32))
        f.create_dataset("joint_margin", data=np.array([0.05], dtype=np.float32))
        f.create_dataset("peak_speed_m_s", data=np.array([4.0], dtype=np.float32))
    scenes = tmp_path / "scenes.h5"
    with h5py.File(scenes, "w") as f:
        f.create_dataset("goal", data=goal[None].astype(np.float32))
        f.create_dataset("allow_contact", data=np.array([0.0], dtype=np.float32))
        f.create_dataset("rgbd", data=np.zeros((1, MAX_SLOTS, 11), dtype=np.float32))
        f.create_dataset("oracle", data=np.zeros((1, MAX_SLOTS, 11), dtype=np.float32))
        f.create_dataset("specs", data=np.asarray([json.dumps(_entries([blocker]))],
                                                  dtype=h5py.string_dtype()))
    out = tmp_path / "labels.h5"
    with pytest.raises(RuntimeError, match="no train labels"):
        build_labels(swings, scenes, "train", out, seed=0)
