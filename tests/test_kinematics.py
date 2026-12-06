import numpy as np
import pytest

from envs.kinematics import Kinematics
from envs.rope_env import RopeEnv


def test_fixed_wrist_inverse_kinematics():
    kin = Kinematics(RopeEnv())
    target_q = kin.space.home + np.array([0.2, 0.25, -0.3, 0.35, -0.25])
    aim = kin.forward(target_q)
    np.testing.assert_allclose(kin.forward(kin.inverse(aim)), aim, atol=1e-5)
    with pytest.raises(ValueError):
        kin.inverse([9, 9, 9])
