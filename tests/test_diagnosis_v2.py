import numpy as np
import torch

from envs.rope_env import RopeEnv
from models.policy import get_model
from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.features import observation


def test_full_response_can_be_observed_without_changing_motion():
    env = RopeEnv(active_joints=5)
    action = env.space.sample(np.random.default_rng(42))
    goal = np.array([-.6, .1, .5])
    base = episode(env, goal, action, "far")
    recorded = episode(env, goal, action, "far", record_motion=True)
    assert base["valid"] and recorded["valid"]
    assert base["cost"] == recorded["cost"]
    np.testing.assert_array_equal(base["trajectory"], recorded["trajectory"])
    assert observation(goal, recorded, "B6")["error"].shape == (6,)
    assert observation(goal, recorded, "D")["trajectory"].shape == (64, 12)


def test_cfm_supports_pose_features_and_six_dimensional_error():
    model = get_model("refine", 32, "full", 18, trajectory_channels=12, error_dim=6)
    batch = {"goal": torch.zeros((2, 3)), "previous": torch.zeros((2, 18)),
             "trajectory": torch.zeros((2, 64, 12)), "error": torch.zeros((2, 6))}
    assert model.encode(batch).shape == (2, 91)
    assert model.sample(batch, torch.Generator().manual_seed(7), 4).shape == (2, 18)
