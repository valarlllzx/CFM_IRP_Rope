import numpy as np

from scripts.diagnosis_v3.control import LIMITS, cem_search
from scripts.diagnosis_v4 import quick_a


def test_best_anchor_ignores_worsening_and_invalid_throws(monkeypatch):
    index = 7
    costs = {1: .12, 2: .19, 3: .08, 4: None, 5: .05}
    step_for_noise = {quick_a.stable_seed(70451, index, step - 1): step for step in costs}
    monkeypatch.setattr(quick_a, "environment", lambda _: object())
    monkeypatch.setattr(quick_a, "initial_action", lambda physics, goal, seed: np.array([1]))

    def choose(env, prior, goal, seed, dynamics, use_cem):
        return np.array([step_for_noise[seed]]), {"proposed": 16, "scored": 16}

    def throw(env, goal, action, task, record_motion):
        cost = costs[action[0]]
        return {"valid": cost is not None, "executed": True, "cost": cost, "success": False}

    monkeypatch.setattr(quick_a, "score_and_choose", choose)
    monkeypatch.setattr(quick_a, "episode", throw)
    data = quick_a.episode_comparison((index, "ordinary", "A", np.zeros(3), None))["methods"]
    assert [r["anchor_step"] for r in data["baseline"]] == [None, 1, 2, 3, 3]
    assert [r["anchor_step"] for r in data["best_cem"]] == [None, 1, 1, 3, 3]
    assert not data["best_cem"][1]["updated_anchor"]


def test_cem_keeps_best_seen_candidate_and_stays_within_local_limits():
    anchor = np.zeros(18)
    proposed = np.tile(.2 * LIMITS, (16, 1))
    proposed[0] = anchor
    counts = []

    def rank(moves):
        counts.append(len(moves))
        assert np.all(np.abs(moves - anchor) <= LIMITS)
        return moves, -(moves ** 2).sum(axis=1)

    result = cem_search(proposed, anchor, rank, 17, rounds=2, batch_size=64)
    np.testing.assert_array_equal(result, anchor)
    assert counts == [16, 64, 64]
