import numpy as np

from scripts.diagnosis_v3.phase1 import LIMITS, METHODS, metrics


def test_critic_pick_uses_planning_mask_without_seeing_numerical_outcome():
    anchor = np.zeros(18)
    trials = [
        {"action": (anchor + LIMITS * 1.1).tolist(), "valid": False, "executed": False, "predicted_gain_m": .5},
        {"action": (anchor + LIMITS * 1.2).tolist(), "valid": False, "executed": True, "predicted_gain_m": .4},
        {"action": anchor.tolist(), "valid": True, "executed": True, "predicted_gain_m": .01,
         "success": True, "cost": .02},
    ]
    context = {"id": 7, "previous": {"action": anchor, "cost": .1}}
    row = metrics(trials, context, METHODS[0], -LIMITS, LIMITS)
    assert row["oracle_hit"] and not row["critic_hit"]
    assert row["critic_selected_out"] and not row["critic_selected_valid"]
    assert row["random_hit_expected"] == .5
