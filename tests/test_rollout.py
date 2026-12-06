import mujoco as mj
import numpy as np
import pytest

from envs.rope_env import RopeEnv


def test_swing_and_virtual_goal():
    env = RopeEnv()
    assert env.model.opt.timestep == 0.002
    assert env.model.opt.integrator == mj.mjtIntegrator.mjINT_DISCRETE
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


def test_short_rope_with_tip_payload():
    env = RopeEnv(settings_overrides={"length": 0.90, "links": 24, "tip_mass": 0.002})
    assert np.isclose(env.model.body_mass[env.body_ids].sum(), env.settings["mass"] + 0.002)
    observation = env.get_observation()
    assert observation["rope"].shape == (25, 3)
    np.testing.assert_allclose(observation["tcp"] - observation["tip"], [0, 0, 0.90], atol=1e-2)
    assert np.isclose(observation["tcp"][2] - observation["tip"][2], 0.90, atol=2e-3)


def test_ground_impact_limits_segment_stretch():
    env = RopeEnv(active_joints=5)
    rng = np.random.default_rng(312)
    action = env.space.sample(rng)
    result = env.execute(action, collision_substeps=True)
    assert result["valid"]
    lengths = np.linalg.norm(np.diff(result["rope_trajectory"], axis=1), axis=2)
    assert np.max(np.abs(lengths / (env.settings["length"] / env.settings["links"]) - 1)) < 0.02


def test_flex_contact_classes_and_self_contact_force():
    env = RopeEnv()
    model, data = env.model, env.data
    hanging = env.get_observation()["rope"]
    joints = model.body_jntadr[env.body_ids]
    slides = model.jnt_qposadr[joints, None] + np.arange(3)
    pinned = env.pinned_count

    def place(vertices):
        env.reset()
        mount_axes = data.body("cable_mount").xmat.reshape(3, 3)
        data.qpos[slides] += (vertices[pinned:] - hanging[pinned:]) @ mount_axes
        mj.mj_forward(model, data)

    ground = hanging.copy()
    ground[-1, 2] = env.settings["radius"] / 2
    place(ground)
    np.testing.assert_array_equal(env._rope_contacts(), [True, False, False])

    arm = np.flatnonzero((model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE) & (model.geom_contype != 0))[0]
    touching_arm = hanging.copy()
    touching_arm[-1] = data.geom_xpos[arm]
    place(touching_arm)
    np.testing.assert_array_equal(env._rope_contacts(), [False, True, False])

    folded = hanging.copy()
    folded[12:] = hanging[11:2:-1] + [1.5 * env.settings["radius"], 0, 0]
    folded[12, 2] -= 0.049
    place(folded)
    np.testing.assert_array_equal(env._rope_contacts(), [False, False, True])
    force = np.empty(6)
    normal_forces = []
    for i, contact in enumerate(data.contact):
        if np.all(contact.flex == env.flex_id):
            mj.mj_contactForce(model, data, i, force)
            normal_forces.append(force[0])
    assert max(normal_forces) > 0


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
