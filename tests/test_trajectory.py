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
