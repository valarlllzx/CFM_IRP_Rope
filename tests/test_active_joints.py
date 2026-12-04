import numpy as np
import torch

from envs.rope_env import RopeEnv
from models.initial_cfm import InitialCFM
from models.refinement_cfm import RefinementCFM


def test_five_joint_swing_uses_two_wrist_joints_and_holds_j6():
    env = RopeEnv(active_joints=5)
    action = env.space.sample(np.random.default_rng(42))
    result = env.execute(action)
    assert action.shape == (18,)
    assert result["valid"] and result["command_trajectory"].shape[1] == 5
    assert np.all(np.ptp(result["joint_trajectory"][:, 3:5], axis=0) > 0.1)
    assert np.max(np.abs(result["joint_trajectory"][:, 5] - env.robot.home[5])) < 1e-3
    env.reset()
    np.testing.assert_array_equal(env.execute(action)["tip_trajectory"], result["tip_trajectory"])


def test_initial_cfm_supports_both_action_widths():
    for dimension in (12, 18):
        model = InitialCFM(width=32, action_dim=dimension)
        batch = {"goal": torch.zeros((2, 3)), "action": torch.zeros((2, dimension))}
        rng = torch.Generator().manual_seed(72)
        assert model.sample(batch, rng, 4).shape == (2, dimension)
        assert torch.isfinite(model.loss(batch, rng))


def test_five_joint_feedback_accepts_previous_18_and_produces_residual_18():
    model = RefinementCFM(width=32, action_dim=18)
    rows = {"goal": torch.zeros((2, 3)), "previous": torch.zeros((2, 18)),
            "trajectory": torch.zeros((2, 64, 3)), "error": torch.zeros((2, 3)),
            "action": torch.zeros((2, 18))}
    rng = torch.Generator().manual_seed(63)
    assert model.encode(rows).shape == (2, 88)
    assert model.sample(rows, rng, 4).shape == (2, 18)
    assert torch.isfinite(model.loss(rows, rng))


def test_temporal_variant_replaces_only_the_trajectory_encoder():
    torch.manual_seed(41)
    baseline = RefinementCFM(width=32, action_dim=18)
    torch.manual_seed(41)
    temporal = RefinementCFM(width=32, action_dim=18, trajectory_encoder="temporal")
    for original, compare in zip(baseline.field.parameters(), temporal.field.parameters()):
        torch.testing.assert_close(original, compare, rtol=0, atol=0)
    rows = {"goal": torch.zeros((2, 3)), "previous": torch.zeros((2, 18)),
            "trajectory": torch.zeros((2, 64, 3)), "error": torch.zeros((2, 3))}
    assert temporal.encode(rows).shape == (2, 88)
    assert temporal.sample(rows, torch.Generator().manual_seed(61), 4).shape == (2, 18)
