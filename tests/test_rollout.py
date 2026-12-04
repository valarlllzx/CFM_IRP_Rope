import numpy as np

from envs.rope_env import RopeEnv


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


def test_refinement_uses_previous_executed_action():
    from scripts.solve import solve

    env = RopeEnv()
    rng = np.random.default_rng(771)
    action = env.space.sample(rng)
    env.reset()
    result = env.execute(action)
    goal = result["tip_trajectory"][80]
    alternative = env.space.sample(rng)

    class FixedPolicy:
        kind = "mlp"

        def __init__(self, output):
            self.output = output
            self.inputs = []

        def propose(self, observation, generator, steps, count):
            self.inputs.append(observation)
            return self.output[None]

    baseline, refinement = FixedPolicy(alternative), FixedPolicy(action)
    history = solve(env, goal, baseline, refinement, trials=5, seed=18,
                    steps=16, proposals=16, threshold=0.03)
    assert len(history) == 2 and history[-1]["error"] < 1e-10
    np.testing.assert_array_equal(refinement.inputs[0]["previous"], alternative)
    np.testing.assert_array_equal(refinement.inputs[0]["trajectory"], history[0]["trajectory"])
    assert set(refinement.inputs[0]) == {"goal", "previous", "trajectory", "error"}
