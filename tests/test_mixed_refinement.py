from types import SimpleNamespace

import h5py
import numpy as np

from datasets.dataset import load_rows
from models.policy import ABSOLUTE_ACTION
from scripts.mixed_refinement import evaluate

from scripts.mixed_refinement.data import mixed_candidate
from scripts.mixed_refinement.success_chains import successful_prefix


def test_old_far_response_uses_geometric_distance_for_mixed_supervision():
    archived = {"action": [0.] * 18, "delta": [0.] * 18, "trajectory": [[0., 0., 0.]] * 64,
                "valid": True, "executed": True, "cost": .15, "success": False, "geometric_error_m": .02}
    mixed = mixed_candidate(archived, .09)
    assert mixed["success"]
    assert mixed["cost"] == .02
    np.testing.assert_allclose(mixed["improvement"], .07)


def test_mixed_relabel_keeps_constraint_rejection_without_a_target():
    archived = {"action": [0.] * 18, "delta": [0.] * 18, "valid": False, "executed": False}
    assert mixed_candidate(archived, .09) == archived


def test_successful_prefix_keeps_only_the_path_from_miss_to_first_hit():
    start = {"valid": True, "cost": .10}
    intermediate = {"valid": True, "cost": .05}
    hit = {"valid": True, "cost": .03}
    assert successful_prefix([start, intermediate], cost_key="cost") == []
    assert successful_prefix([hit], cost_key="cost") == []
    assert successful_prefix([start, {"valid": False}, hit], cost_key="cost") == []
    assert successful_prefix([start, intermediate, hit, hit], cost_key="cost") == [start, intermediate, hit]


def test_refinement_interprets_complete_actions_and_legacy_deltas(monkeypatch):
    previous = {"action": np.ones(18)}
    complete = np.full((1, 18), 1.25)
    policy = SimpleNamespace(action_representation=ABSOLUTE_ACTION)
    env = SimpleNamespace(space=SimpleNamespace(plan=lambda action: None))
    chosen = {"cfm": "checkpoint.pt"}
    monkeypatch.setattr(evaluate, "model", lambda path: policy)
    monkeypatch.setattr(evaluate, "observation", lambda goal, previous, variant: {})
    monkeypatch.setattr(evaluate, "sample", lambda policy, obs, noise, count: complete)

    action, total = evaluate.choose_refinement(env, chosen, previous, [0, 0, 0], 0, first=True, limit_step=False)
    assert total == 1
    np.testing.assert_array_equal(action, complete[0])
    bounded, _ = evaluate.choose_refinement(env, chosen, previous, [0, 0, 0], 0, first=True)
    np.testing.assert_allclose(bounded, previous["action"] + evaluate.LIMITS)

    policy.action_representation = None
    complete.fill(.01)
    legacy, _ = evaluate.choose_refinement(env, chosen, previous, [0, 0, 0], 0, first=True)
    np.testing.assert_allclose(legacy, previous["action"] + .01)


def test_action_target_can_read_complete_successor_from_the_same_rows(tmp_path):
    path = tmp_path / "chains.h5"
    anchors = np.arange(54, dtype=np.float32).reshape(3, 18)
    deltas = np.full_like(anchors, .05)
    with h5py.File(path, "w") as file:
        group = file.create_group("train/mixed")
        group["previous"] = anchors
        group["action"] = deltas
        group["next_action"] = anchors + deltas

    fields = ("previous", "action")
    residual = load_rows(path, "train", fields, limit=2, seed=31)
    complete = load_rows(path, "train", fields, limit=2, seed=31, action_field="next_action")
    np.testing.assert_array_equal(complete["previous"], residual["previous"])
    np.testing.assert_array_equal(complete["action"], residual["previous"] + residual["action"])
