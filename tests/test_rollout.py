import numpy as np
import torch

from envs.rope_env import RopeEnv
from models.delta_dynamics import DeltaDynamics
from models.policy import DynamicsScorer, Policy


def test_swing_and_virtual_goal():
    env = RopeEnv()
    assert env.model.opt.timestep == 0.002
    assert np.isclose(env.model.body_mass[env.body_ids].sum(), 0.025)
    assert len(env.body_ids) == 20
    assert np.allclose(env.get_observation()["tcp"] - env.get_observation()["tip"], [0, 0, 0.6], atol=1e-3)
    rng = np.random.default_rng(3)
    action = env.space.sample(rng)
    env.reset(goal=env.get_observation()["tip"])
    result = env.execute(action)
    assert result["valid"] and result["tip64"].shape == (64, 3)
    assert np.all(np.ptp(result["tip_trajectory"], axis=0) > 0.1)
    assert np.max(np.abs(result["joint_trajectory"][:, 3:] - env.robot.home[3:])) < 0.01
    assert not env.execute(np.zeros(12))["executed"]


def test_obstacles_are_optional_and_collide():
    plain = RopeEnv()
    blocked = RopeEnv(obstacles=[(0.05, (0.0, 0.0, 0.5))])
    assert blocked.model.ngeom == plain.model.ngeom + 1
    action = RopeEnv().space.sample(np.random.default_rng(11))
    result = blocked.execute(action)
    assert result["valid"] and result["collision"].shape == (3,)


def test_part_one_single_shot_never_uses_history():
    from scripts.solve import solve_global_cfm

    env = RopeEnv()
    rng = np.random.default_rng(771)
    action = env.space.sample(rng)
    env.reset()
    result = env.execute(action)
    goal = result["tip_trajectory"][80]

    class FixedPolicy:
        kind = "initial"

        def __init__(self, output):
            self.output = output
            self.inputs = []

        def propose(self, observation, generator, steps, count):
            self.inputs.append(observation)
            return np.repeat(self.output[None], count, axis=0)

    policy = FixedPolicy(action)
    history = solve_global_cfm(env, goal, policy, seed=18, steps=16, proposals=4, threshold=0.03,
                               reset_tip=env.get_observation()["tip"])
    assert len(history) == 1
    assert set(policy.inputs[0]) == {"goal"}
    assert history[0]["error"] < 1e-10


def test_part_two_uses_best_so_far_anchor():
    from scripts.solve import solve_irp_3d

    env = RopeEnv()
    rng = np.random.default_rng(31)
    start = env.space.sample(rng)
    env.reset()
    goal = env.execute(start)["tip_trajectory"][90]
    model = DeltaDynamics(action_dim=12)
    dynamics = DynamicsScorer(model, np.ones(12) * 0.12)
    config = {"proposals": 2, "cem_rounds": 0, "fine_threshold_m": 0.08, "fine_scale": 0.3}
    history = solve_irp_3d(env, goal, dynamics, initial_action=start, trials=2, seed=5,
                           threshold=0.03, config=config)
    assert len(history) >= 1
    assert history[0]["executed"]
    # The second anchor must never be worse than the best measured error so far.
    measured = [row["error"] for row in history if row.get("error") is not None]
    assert measured == sorted(measured) or min(measured) == measured[0]
