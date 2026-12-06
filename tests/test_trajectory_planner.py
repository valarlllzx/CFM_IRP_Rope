from types import SimpleNamespace

import numpy as np
import pytest

from envs.config import config
from envs.trajectory import ActionSpace, direction_from_2d
from scripts.solve import solve_global_cfm
from scripts.trajectory_planner import TrajectoryPlanner, rope_curvature


def rollout(offset, speed=2.0, joint=-1.57, direction=np.array([0.0, 1.0, 0.0])):
    d = direction / np.linalg.norm(direction)
    return {
        "valid": True,
        "times": np.array([0.0, 0.01]),
        "tip_trajectory": np.array([[offset, 0.0, 0.0] - 0.01 * speed * d, [offset, 0.0, 0.0]]),
        "joint_trajectory": np.full((2, 5), joint),
        "tip64": np.zeros((64, 3)),
        "collision": np.array([False, False, False]),
        "rope_trajectory": np.tile([[0., 0, 0], [0.05, 0, 0], [0.10, 0, 0]], (2, 1, 1)),
    }


def test_curvature_scores_spatial_bending_and_transient_folds():
    result = rollout(0.01)
    straight = np.repeat(result["rope_trajectory"][:1], 20, axis=0)
    straight += np.arange(20)[:, None, None]
    assert rope_curvature(straight) == 0
    folded = straight.copy()
    folded[-1, 2] = folded[-1, 1] + [0, 0.05, 0]
    assert rope_curvature(folded) == pytest.approx((np.pi / 2) / 0.05 / np.sqrt(2))
    for nodes in [11, 31]:
        angle = np.linspace(0, np.pi / 2, nodes)
        arc = 0.2 * np.stack((np.cos(angle), np.sin(angle), np.zeros_like(angle)), axis=1)
        assert rope_curvature(arc[None]) == pytest.approx(5, rel=0.002)
    space = ActionSpace(5)
    env = SimpleNamespace(space=space)
    settings = config("train")["initial_cfm"]["planning"]
    curved = dict(result, rope_trajectory=np.repeat(folded[-1:], 2, axis=0),
                  joint_trajectory=np.tile(space.home, (2, 1)))
    plain = dict(result, joint_trajectory=np.tile(space.home, (2, 1)))
    planner = TrajectoryPlanner(env, settings)
    assert planner.cost(curved, [0, 0, 0], 0.05)["cost"] > planner.cost(plain, [0, 0, 0], 0.05)["cost"]


def test_speed_cost_penalizes_slow_pendulum_and_favors_dynamic_whip():
    space = ActionSpace(5)
    env = SimpleNamespace(space=space)
    planner = TrajectoryPlanner(env, config("train")["initial_cfm"]["planning"])
    slow = dict(rollout(0.0, speed=0.4), joint_trajectory=np.tile(space.home, (2, 1)))
    fast = dict(rollout(0.0, speed=3.5), joint_trajectory=np.tile(space.home, (2, 1)))
    c_slow = planner.cost(slow, [0, 0, 0], 0.05)
    c_fast = planner.cost(fast, [0, 0, 0], 0.05)
    assert c_slow["speed_cost"] > c_fast["speed_cost"]
    assert not c_slow["accepted"] and c_fast["accepted"]


def test_cost_has_four_named_terms_and_direction_alignment():
    space = ActionSpace(5)
    env = SimpleNamespace(space=space)
    planner = TrajectoryPlanner(env, config("train")["initial_cfm"]["planning"])
    pos = np.array([0.0, 2.0, 1.7])
    d2_up = np.array([1.0, 0.0])
    d3_up = direction_from_2d(pos, d2_up)
    aligned = {
        "valid": True,
        "times": np.array([0.0, 0.01]),
        "tip_trajectory": np.array([pos - 0.02 * d3_up, pos]),
        "joint_trajectory": np.tile(space.home, (2, 1)),
        "collision": np.array([False, False, False]),
        "rope_trajectory": np.tile([[0., 0, 0], [0.05, 0, 0], [0.10, 0, 0]], (2, 1, 1)),
    }
    opposed = dict(aligned, tip_trajectory=np.array([pos + 0.02 * d3_up, pos]))
    s_ok = planner.cost(aligned, np.r_[pos, d2_up], 0.05)
    s_bad = planner.cost(opposed, np.r_[pos, d2_up], 0.05)
    assert {"target_cost", "speed_cost", "limit_cost", "curvature_cost"} <= set(s_ok)
    assert s_ok["cost"] == pytest.approx(
        s_ok["target_cost"] + s_ok["speed_cost"] + s_ok["limit_cost"] + s_ok["curvature_cost"])
    assert s_ok["accepted"] and not s_bad["accepted"]
    assert s_bad["target_cost"] > s_ok["target_cost"]


def test_only_the_lowest_cost_candidate_reaches_execution_environment():
    space = ActionSpace(5)
    rng = np.random.default_rng(92)
    actions = [space.sample(rng) for _ in range(3)]
    calls, resets, executed = [], [], []

    def simulate(action, **kwargs):
        calls.append(action)
        if len(calls) == 2:
            return {"valid": False}
        res = rollout(0.08 if len(calls) == 1 else 0.01)
        res["joint_trajectory"] = np.tile(space.home, (2, 1))
        return res

    def execute(action, **kwargs):
        executed.append(action)
        res = rollout(0.02)
        res["joint_trajectory"] = np.tile(space.home, (2, 1))
        return res

    planning = SimpleNamespace(space=space, reset=resets.append, execute=simulate)
    env = SimpleNamespace(space=space, reset=lambda goal: None, execute=execute)
    policy = SimpleNamespace(propose=lambda *args: actions, model=SimpleNamespace(goal_dim=3))
    planner = TrajectoryPlanner(planning, config("train")["initial_cfm"]["planning"])
    kwargs = dict(seed=1, steps=1, proposals=3, threshold=0.05, planner=planner)
    row, = solve_global_cfm(env, np.zeros(3), policy, **kwargs)
    assert len(resets) == len(calls) == row["planning_rollouts"] == 3
    assert row["scored_rollouts"] == 2 and len(executed) == 1
    np.testing.assert_array_equal(executed[0], actions[2])
    assert row["planned"]["distance_m"] == pytest.approx(0.01)
    assert row["error"] == pytest.approx(0.02)
    planning.execute = lambda *args, **kwargs: {"valid": False}
    failed, = solve_global_cfm(env, np.zeros(3), policy, **kwargs)
    assert failed["action"] is None and not failed["executed"] and len(executed) == 1
