import numpy as np
import torch

from envs.rope_env import RopeEnv
from models.initial_cfm import InitialCFM


def test_five_joint_swing_uses_five_active_joints_and_holds_j6():
    env = RopeEnv(active_joints=5)
    action = env.space.sample(np.random.default_rng(42))
    result = env.execute(action)
    assert action.shape == (21,)
    assert result["valid"] and result["command_trajectory"].shape[1] == 5
    assert np.all(np.ptp(result["joint_trajectory"][:, :5], axis=0) > 0.05)
    assert np.max(np.abs(result["joint_trajectory"][:, 5] - env.robot.home[5])) < 1e-3
    env.reset()
    np.testing.assert_array_equal(env.execute(action)["tip_trajectory"], result["tip_trajectory"])


def test_initial_cfm_supports_action_and_goal_widths():
    for dimension in (13, 21):
        model = InitialCFM(width=32, action_dim=dimension, goal_dim=5)
        batch = {"goal": torch.zeros((2, 5)), "action": torch.zeros((2, dimension))}
        rng = torch.Generator().manual_seed(72)
        assert model.sample(batch, rng, 4).shape == (2, dimension)
        assert torch.isfinite(model.loss(batch, rng))
