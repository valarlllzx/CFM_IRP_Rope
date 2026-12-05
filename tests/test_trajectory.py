import numpy as np
import pytest

from envs.trajectory import ActionSpace, goal_error, resample


def test_clamped_spline_and_motion_limits():
    space = ActionSpace()
    action = space.sample(np.random.default_rng(20))
    plan = space.plan(action)
    np.testing.assert_allclose(plan(plan.x[1:]), action[:9].reshape(3, 3))
    np.testing.assert_allclose(plan(plan.x[[0, -1]], 1), 0, atol=1e-12)
    with pytest.raises(ValueError, match="speed or acceleration"):
        space.plan(np.r_[action[:9], [0.2] * 3])
    with pytest.raises(ValueError):
        space.plan(np.full(12, np.nan))


def test_trajectory_resampling_and_error():
    trajectory = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])
    output = resample(np.array([0, 1, 2]), trajectory)
    np.testing.assert_array_equal(output[[0, -1]], trajectory[[0, -1]])
    distance, error = goal_error(trajectory, [1, 0.02, 0])
    assert distance == 0.02
    np.testing.assert_array_equal(error, [0, 0.02, 0])


def test_serialized_duration_bound_is_executable():
    space = ActionSpace()
    stored = np.r_[np.tile(space.home, 3), np.repeat(space.duration[1], 3)].astype(np.float32)
    spline = space.plan(stored)
    assert spline.x[-1] == 3 * space.duration[1]
    stored[-1] = np.nextafter(stored[-1], np.float32(np.inf))
    with pytest.raises(ValueError, match="duration out of bounds"):
        space.plan(stored)
