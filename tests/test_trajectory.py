import numpy as np
import pytest

from envs.trajectory import (
    ActionSpace,
    direction_from_2d,
    goal_error,
    measure,
    project_arrival,
    resample,
    sample_workspace_goals,
    workspace_cone_mask,
)


def test_clamped_spline_duration_adjustment_and_limits():
    space = ActionSpace(5)
    action = space.sample(np.random.default_rng(20))
    assert action.shape == (21,)
    plan = space.plan(action)
    np.testing.assert_allclose(plan(plan.x[1:]), action[:-1].reshape(4, 5))
    np.testing.assert_allclose(plan(plan.x[[0, -1]], 1), 0, atol=1e-12)
    # Very small duration gets adjusted upward to respect 2.0 rad/s limit, or rejected if > max duration.
    a = space.home + 0.5 * (space.upper - space.home)
    b = space.home + 0.5 * (space.lower - space.home)
    big_move = np.r_[a, b, a, b, 0.5]
    with pytest.raises(ValueError, match="speed or acceleration"):
        space.plan(big_move)
    with pytest.raises(ValueError):
        space.plan(np.full(21, np.nan))


def test_three_joint_sampling_produces_a_feasible_action():
    space = ActionSpace(3)
    action = space.sample(np.random.default_rng(20))
    assert action.shape == (13,)
    assert space.plan(action)(0).shape == (3,)


def test_trajectory_resampling_and_error():
    trajectory = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    output = resample(np.array([0, 1, 2]), trajectory)
    np.testing.assert_array_equal(output[[0, -1]], trajectory[[0, -1]])
    distance, error = goal_error(trajectory, [1, 0.02, 0])
    assert distance == 0.02
    np.testing.assert_array_equal(error, [0, 0.02, 0])


def test_serialized_duration_bound_is_executable():
    space = ActionSpace(5)
    stored = np.r_[np.tile(space.home, 4), space.duration[1]].astype(np.float32)
    spline = space.plan(stored)
    assert spline.x[-1] == pytest.approx(space.duration[1])
    stored[-1] = np.nextafter(stored[-1], np.float32(np.inf))
    with pytest.raises(ValueError, match="duration out of bounds"):
        space.plan(stored)


def test_workspace_cone_and_4d_arrival_geometry():
    rng = np.random.default_rng(7)
    pos, _, dir_2d, goals_4d = sample_workspace_goals(50, rng)
    assert goals_4d.shape == (50, 5)
    assert workspace_cone_mask(pos).all()
    assert not workspace_cone_mask([[0.0, 0.5, 1.7], [0.0, 3.0, 1.7], [0.0, 2.0, 2.7]]).any()
    for p, d2 in zip(pos[:10], dir_2d[:10]):
        d3 = direction_from_2d(p, d2)
        d2_rt, _, spd = project_arrival(2.5 * d3, p)
        assert spd == pytest.approx(2.5, abs=1e-5)
        np.testing.assert_allclose(d2_rt, d2, atol=1e-5)
    p = np.array([0.0, 2.0, 1.7])
    d2 = np.array([1.0, 0.0])
    d3 = direction_from_2d(p, d2)
    result = {"times": np.array([0.0, 0.01]), "tip_trajectory": np.array([p - 0.02 * d3, p])}
    sc = measure(result, np.r_[p, d2], threshold=0.05)
    assert sc["success"] and sc["angle_error_deg"] < 1e-3 and sc["speed_along_m_s"] == pytest.approx(2.0)


def test_planner_obstacle_contact_parity_and_curvature_weights():
    from types import SimpleNamespace
    from envs.config import config
    from scripts.trajectory_planner import TrajectoryPlanner, rope_curvature

    space = ActionSpace(5)
    settings = config("train")["initial_cfm"]["planning"]
    pos = np.array([0.0, 2.0, 1.7])
    d2_up = np.array([1.0, 0.0])
    d3_up = direction_from_2d(pos, d2_up)
    bent_rope = np.tile([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.05, 0.05, 0.0]], (2, 1, 1))
    curv = rope_curvature(bent_rope)
    base_res = {
        "valid": True,
        "times": np.array([0.0, 0.15]),
        "tip_trajectory": np.array([pos - 0.45 * d3_up, pos]),
        "joint_trajectory": np.tile(space.home, (2, 1)),
        "collision": np.array([False, False, False]),
        "obstacle_collision": False,
        "arm_obstacle_collision": False,
        "first_obstacle_contact_s": None,
        "rope_trajectory": bent_rope,
    }

    planner_plain = TrajectoryPlanner(SimpleNamespace(space=space), settings)
    planner_obs = TrajectoryPlanner(SimpleNamespace(space=space, obstacle_ids=np.array([1])), settings)

    c_plain = planner_plain.cost(base_res, np.r_[pos, d2_up], 0.05)
    c_avoid = planner_obs.cost(base_res, np.r_[pos, d2_up], 0.05, allow_contact=False)
    assert c_plain["curvature_cost"] == pytest.approx(0.25 * (curv / 6.0) ** 2)
    assert c_avoid["curvature_cost"] == pytest.approx(0.80 * (curv / 6.0) ** 2)

    wrap_res = dict(
        base_res,
        collision=np.array([False, True, False]),
        obstacle_collision=True,
        first_obstacle_contact_s=0.10,
    )
    c_disallowed = planner_obs.cost(wrap_res, np.r_[pos, d2_up], 0.05, allow_contact=False)
    assert not c_disallowed["accepted"] and c_disallowed["collision"] and c_disallowed["limit_cost"] >= 10.0

    c_wrap = planner_obs.cost(wrap_res, np.r_[pos, d2_up], 0.05, allow_contact=True)
    assert c_wrap["accepted"] and not c_wrap["collision"]
    assert c_wrap["curvature_cost"] == pytest.approx(0.15 * (curv / 6.0) ** 2)

    too_late = dict(wrap_res, first_obstacle_contact_s=0.13)
    assert not planner_obs.cost(too_late, np.r_[pos, d2_up], 0.05, allow_contact=True)["accepted"]

    arm_hit = dict(wrap_res, arm_obstacle_collision=True)
    assert not planner_obs.cost(arm_hit, np.r_[pos, d2_up], 0.05, allow_contact=True)["accepted"]

    ground_hit = dict(wrap_res, collision=np.array([True, True, False]))
    assert not planner_obs.cost(ground_hit, np.r_[pos, d2_up], 0.05, allow_contact=True)["accepted"]


def test_planner_choose_enables_substeps_with_obstacles():
    from types import SimpleNamespace
    from envs.config import config
    from scripts.trajectory_planner import TrajectoryPlanner

    space = ActionSpace(5)
    settings = config("train")["initial_cfm"]["planning"]
    pos = np.array([0.0, 2.0, 1.7])
    substeps_seen = []

    def make_env(obs_ids):
        def _exec(action, **kwargs):
            substeps_seen.append(kwargs.get("collision_substeps"))
            return {
                "valid": True,
                "times": np.array([0.0, 0.10]),
                "tip_trajectory": np.array([pos - [0.0, 0.0, 0.2], pos]),
                "joint_trajectory": np.tile(space.home, (2, 1)),
                "collision": np.array([False, True, False]),
                "obstacle_collision": True,
                "arm_obstacle_collision": False,
                "first_obstacle_contact_s": 0.05,
                "rope_trajectory": np.tile([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.10, 0.0, 0.0]], (2, 1, 1)),
            }

        return SimpleNamespace(space=space, obstacle_ids=obs_ids, reset=lambda g: None, execute=_exec)

    act = space.sample(np.random.default_rng(5))
    _, info_plain = TrajectoryPlanner(make_env(np.array([], dtype=int)), settings).choose([act], pos, 0.05)
    _, info_obs = TrajectoryPlanner(make_env(np.array([3], dtype=int)), settings).choose(
        [act], pos, 0.05, allow_contact=True,
    )
    assert substeps_seen == [False, True]
    assert not info_plain["planned"]["accepted"]
    assert info_obs["planned"]["accepted"]
