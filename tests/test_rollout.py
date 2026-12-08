import mujoco as mj
import numpy as np
import pytest

from envs.rope_env import RopeEnv


def test_swing_and_virtual_goal():
    env = RopeEnv()
    assert env.model.opt.timestep == 0.001
    assert env.model.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICIT
    assert env.model.nflex == 1 and env.model.flex_vertadr[env.flex_id] == 0
    assert env.model.nflexvert == env.settings["links"] + 1
    assert np.isclose(env.model.body_mass[env.body_ids].sum(), env.settings["mass"])
    assert len(env.body_ids) == env.settings["links"] - 1
    assert np.allclose(env.get_observation()["tcp"] - env.get_observation()["tip"], [0, 0, 1.0], atol=1e-2)
    assert np.isclose(env.get_observation()["tcp"][2] - env.get_observation()["tip"][2], 1.0, atol=2e-3)
    rng = np.random.default_rng(3)
    action = env.space.sample(rng)
    assert action.shape == (21,)
    env.reset(goal=env.get_observation()["tip"])
    result = env.execute(action)
    assert result["valid"] and result["tip64"].shape == (64, 3)
    rope = result["rope_trajectory"]
    np.testing.assert_array_equal(rope[:, 0], result["tcp_trajectory"])
    np.testing.assert_array_equal(rope[:, -1], result["tip_trajectory"])
    lengths = np.linalg.norm(np.diff(rope, axis=1), axis=2)
    assert np.max(np.abs(lengths / (env.settings["length"] / env.settings["links"]) - 1)) < 0.02
    assert np.all(np.ptp(result["tip_trajectory"], axis=0) > 0.1)
    assert np.max(np.abs(result["joint_trajectory"][:, 5] - env.robot.home[5])) < 0.01
    assert not env.execute(np.zeros(21))["executed"]


def test_obstacles_are_optional_and_collide():
    plain = RopeEnv()
    action = plain.space.sample(np.random.default_rng(11))
    reference = plain.execute(action)
    assert reference["valid"]
    tip = reference["tip_trajectory"]
    farthest = np.argmax(np.linalg.norm(tip[:, :2] - tip[0, :2], axis=1))
    blocked = RopeEnv(obstacles=iter([(0.05, tip[farthest])]))
    assert blocked.model.ngeom == plain.model.ngeom + 1
    result = blocked.execute(action, collision_substeps=True)
    assert result["valid"] and result["collision"][1]
    assert result["obstacle_collision"]
    assert result["first_obstacle_contact_s"] is not None


def test_short_rope_with_tip_payload():
    env = RopeEnv(settings_overrides={"length": 0.90, "links": 24, "tip_mass": 0.002})
    assert np.isclose(env.model.body_mass[env.body_ids].sum(), env.settings["mass"] + 0.002)
    observation = env.get_observation()
    assert observation["rope"].shape == (25, 3)
    np.testing.assert_allclose(observation["tcp"] - observation["tip"], [0, 0, 0.90], atol=1e-2)
    assert np.isclose(observation["tcp"][2] - observation["tip"][2], 0.90, atol=2e-3)


def test_articulated_rope_folds_in_the_fixed_recoil_without_axial_strain():
    env = RopeEnv()
    action = env.space.whip_seeds[0]
    result = env.execute(action, collision_substeps=True)
    assert result["valid"]
    rope = result["rope_trajectory"]
    lengths = np.linalg.norm(np.diff(rope, axis=1), axis=2)
    np.testing.assert_allclose(lengths, env.settings["length"] / env.settings["links"], atol=1e-12)
    assert np.linalg.norm(rope[:, -1] - rope[:, 0], axis=1).min() < 0.75 * env.settings["length"]
    # The inward part of the fixed action should bend the upper half, too.
    upper = rope[np.argmin(np.abs(result["times"] - 1.12)), :env.settings["links"] // 2 + 1]
    chord = upper[-1] - upper[0]
    offset = np.linalg.norm(np.cross(upper - upper[0], chord), axis=1) / np.linalg.norm(chord)
    assert offset.max() > 0.09
    for start, end, limit in ((1.35, 1.70, 0.106), (1.75, 2.10, 0.035)):
        focus = (result["times"] >= start) & (result["times"] <= end)
        height = rope[focus, -1, 2]
        assert np.max(height - np.minimum.accumulate(height)) < limit
    env.reset()
    replay = env.execute(action)
    np.testing.assert_array_equal(replay["rope_trajectory"], rope)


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
    policy.model = type("M", (), {"goal_dim": 3})()
    history = solve_global_cfm(env, goal, policy, seed=18, steps=16, proposals=4, threshold=0.05)
    assert len(history) == 1
    assert set(policy.inputs[0]) == {"goal"}
    assert history[0]["error"] < 1e-10
