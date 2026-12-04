import numpy as np
import pytest

from envs.rope_env import RopeEnv, RopeScales


@pytest.mark.parametrize("scales", [RopeScales(), RopeScales(0.7, 0.6), RopeScales(1.3, 1.4)])
def test_full_reset_reproduces_rollout(scales):
    env = RopeEnv(scales)
    action = env.space.sample(np.random.default_rng(14))
    result = env.execute(action)
    assert result["valid"]
    env.reset()
    repeated = env.execute(action)
    np.testing.assert_array_equal(result["rope_trajectory"], repeated["rope_trajectory"])
    np.testing.assert_array_equal(result["joint_trajectory"], repeated["joint_trajectory"])
    assert env.settled_speed < 0.001
