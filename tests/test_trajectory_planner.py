from types import SimpleNamespace

import numpy as np
import pytest

from envs.config import config
from envs.trajectory import ActionSpace
from scripts.solve import solve_global_cfm
from scripts.trajectory_planner import TrajectoryPlanner, rope_curvature


def rollout(offset, speed=1.0, joint=0.0):
    return {"valid": True, "times": np.array([0, 0.01]),
            "tip_trajectory": np.array([[offset, speed * 0.01, 0], [offset, 0, 0]]),
            "joint_trajectory": np.full((2, 1), joint), "tip64": np.zeros((64, 3)),
            "rope_trajectory": np.tile([[0., 0, 0], [0.03, 0, 0], [0.06, 0, 0]], (2, 1, 1))}


def test_curvature_scores_spatial_bending_and_transient_folds():
    result = rollout(0.01)
    straight = np.repeat(result["rope_trajectory"][:1], 20, axis=0)
    straight += np.arange(20)[:, None, None]  # a moving straight rope
    assert rope_curvature(straight) == 0
    folded = straight.copy()
    folded[-1, 2] = folded[-1, 1] + [0, 0.03, 0]
    assert rope_curvature(folded) == pytest.approx((np.pi / 2) / 0.03 / np.sqrt(2))
    for nodes in [11, 31]:
        angle = np.linspace(0, np.pi / 2, nodes)
        arc = 0.2 * np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=1)
        assert rope_curvature(arc[None]) == pytest.approx(5, rel=0.002)
    env = SimpleNamespace(space=SimpleNamespace(active_joints=1, lower=np.array([-1]), upper=np.array([1])))
    settings = config("train")["initial_cfm"]["planning"]
    curved = dict(result, rope_trajectory=np.repeat(folded[-1:], 2, axis=0))
    planner = TrajectoryPlanner(env, settings)
    assert planner.cost(curved, [0, 0, 0], 0.03)["cost"] > planner.cost(result, [0, 0, 0], 0.03)["cost"]
    disabled = TrajectoryPlanner(env, dict(settings, curvature_weight=0))
    del curved["rope_trajectory"]
    assert disabled.cost(curved, [0, 0, 0], 0.03)["cost"] == pytest.approx(1/3)


def test_cost_uses_speed_at_closest_frame_and_joint_margin():
    env = SimpleNamespace(space=SimpleNamespace(active_joints=1, lower=np.array([-1]), upper=np.array([1])))
    planner = TrajectoryPlanner(env, config("train")["initial_cfm"]["planning"])
    clean = planner.cost(rollout(0.015), [0, 0, 0], 0.03)
    assert clean["cost"] == pytest.approx(0.5)
    slow = planner.cost(rollout(0.015, 0.1), [0, 0, 0], 0.03)
    close = planner.cost(rollout(0.015, joint=0.98), [0, 0, 0], 0.03)
    assert slow["speed_cost"] > 0 and slow["limit_cost"] == 0
    assert close["limit_cost"] > 0 and close["speed_cost"] == 0


def test_only_the_lowest_cost_candidate_reaches_execution_environment():
    space = ActionSpace()
    rng = np.random.default_rng(92)
    actions = [space.sample(rng) for _ in range(3)]
    calls, resets, executed = [], [], []

    def simulate(action, **kwargs):
        calls.append(action)
        if len(calls) == 2:
            return {"valid": False}
        result = rollout(0.08 if len(calls) == 1 else 0.01)
        result["joint_trajectory"] = np.tile(space.home, (2, 1))
        return result

    def execute(action, **kwargs):
        executed.append(action)
        return rollout(0.02)

    planning = SimpleNamespace(space=space, reset=resets.append, execute=simulate)
    env = SimpleNamespace(space=space, reset=lambda goal: None, execute=execute)
    policy = SimpleNamespace(propose=lambda *args: actions)
    planner = TrajectoryPlanner(planning, config("train")["initial_cfm"]["planning"])
    kwargs = dict(seed=1, steps=1, proposals=3, threshold=0.03, planner=planner)
    row, = solve_global_cfm(env, np.zeros(3), policy, **kwargs)
    assert len(resets) == len(calls) == row["planning_rollouts"] == 3
    assert row["scored_rollouts"] == 2 and len(executed) == 1
    np.testing.assert_array_equal(executed[0], actions[2])
    assert row["planned"]["distance_m"] == pytest.approx(0.01)
    assert row["error"] == pytest.approx(0.02)
    planning.execute = lambda *args, **kwargs: {"valid": False}
    failed, = solve_global_cfm(env, np.zeros(3), policy, **kwargs)
    assert failed["action"] is None and not failed["executed"] and len(executed) == 1
