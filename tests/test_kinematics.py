import numpy as np
import pytest

from envs.kinematics import Kinematics
from envs.rope_env import RopeEnv


def test_fixed_wrist_inverse_kinematics():
    kin = Kinematics(RopeEnv())
    aim = kin.forward([0.28, -1.51, 0.91])
    np.testing.assert_allclose(kin.forward(kin.inverse(aim)), aim, atol=1e-6)
    with pytest.raises(ValueError):
        kin.inverse([9, 9, 9])
