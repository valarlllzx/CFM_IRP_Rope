import numpy as np

from envs.trajectory import ActionSpace
from scripts.search_obstacle_actions import sample_brisk_action, score_candidate


def _metrics(**overrides):
    base = {
        "dist_m": 0.02,
        "hit_tick": 150,
        "hit_time_s": 1.50,
        "duration_s": 1.60,
        "tip_speed_hit_m_s": 4.2,
        "peak_tip_speed_m_s": 6.5,
        "curvature_full_m_inv": 4.0,
        "curvature_strike_m_inv": 3.5,
        "x_span_m": 0.90,
        "z_span_m": 0.40,
        "joint_path_rad": 3.4,
        "joint_reversals": 5,
        "tip_path_to_hit_m": 2.6,
        "tcp_x_span_m": 0.70,
        "tcp_z_span_m": 0.45,
        "opposite_side_whip": True,
        "obs_hit": False,
        "first_obs_t_s": None,
        "arm_obs_hit": False,
    }
    base.update(overrides)
    return base


def test_score_candidate_prefers_low_curvature_as_dominant_term_without_collision():
    clean_low = _metrics(curvature_full_m_inv=4.0, curvature_strike_m_inv=3.5, dist_m=0.025)
    loopy_high = _metrics(curvature_full_m_inv=13.5, curvature_strike_m_inv=12.0, dist_m=0.005)
    q1, obj1, r1 = score_candidate(clean_low, expect_obstacle_collision=False)
    q2, obj2, r2 = score_candidate(loopy_high, expect_obstacle_collision=False)
    assert q1 and q2
    assert r1 < r2 and obj1 < obj2


def test_score_candidate_prefers_fast_whip_and_rejects_sluggish_pendulum():
    slow_pendulum = _metrics(curvature_full_m_inv=1.2, curvature_strike_m_inv=1.2,
                             tip_speed_hit_m_s=0.7, peak_tip_speed_m_s=1.2)
    q_slow, obj_slow, _ = score_candidate(slow_pendulum, expect_obstacle_collision=False)
    assert not q_slow

    medium_whip = _metrics(tip_speed_hit_m_s=2.0, peak_tip_speed_m_s=3.2)
    fast_whip = _metrics(tip_speed_hit_m_s=5.0, peak_tip_speed_m_s=8.0)
    q_med, obj_med, r_med = score_candidate(medium_whip, expect_obstacle_collision=False)
    q_fast, obj_fast, r_fast = score_candidate(fast_whip, expect_obstacle_collision=False)
    assert q_med and q_fast
    assert r_fast < r_med and obj_fast < obj_med and obj_fast < obj_slow


def test_score_candidate_enforces_collision_and_horizontality_gates():
    unwanted_obs = _metrics(obs_hit=True, first_obs_t_s=1.20)
    q_bad, obj_bad, _ = score_candidate(unwanted_obs, expect_obstacle_collision=False)
    assert not q_bad and obj_bad > 20.0

    valid_wrap = _metrics(obs_hit=True, first_obs_t_s=1.35, hit_time_s=1.42,
                          curvature_full_m_inv=11.0, curvature_strike_m_inv=8.0)
    q_wrap, _, _ = score_candidate(valid_wrap, expect_obstacle_collision=True)
    assert q_wrap

    vertical_in_slot = _metrics(x_span_m=0.40, z_span_m=0.75)
    q_vert, _, _ = score_candidate(vertical_in_slot, horizontal_only=True)
    assert not q_vert

    same_side_hack = _metrics(x_span_m=0.80, z_span_m=0.40, opposite_side_whip=False)
    q_same, _, _ = score_candidate(same_side_hack, horizontal_only=True)
    assert not q_same


def test_score_candidate_penalizes_wasted_loops_and_extra_reversals():
    clean_human = _metrics(joint_path_rad=3.3, joint_reversals=5, tip_path_to_hit_m=2.5)
    wasted_loops = _metrics(joint_path_rad=8.5, joint_reversals=16, tip_path_to_hit_m=6.8)
    q1, _, r1 = score_candidate(clean_human, expect_obstacle_collision=False)
    q2, _, r2 = score_candidate(wasted_loops, expect_obstacle_collision=False)
    assert q1 and q2 and r1 < r2


def test_sample_brisk_action_respects_planned_duration_and_limits():
    space = ActionSpace(5)
    rng = np.random.default_rng(123)
    for _ in range(25):
        action = sample_brisk_action(space, rng, max_planned_duration=2.30)
        spline = space.plan(action)
        assert float(spline.x[-1]) <= 2.30 + 1e-6


def test_score_candidate_applies_curvature_blend_hinge_and_max_cap():
    # Equal full/strike means curv_eff == full == strike; check exact hinge above 4.5 m^-1.
    m4 = _metrics(curvature_full_m_inv=4.0, curvature_strike_m_inv=4.0)
    m9 = _metrics(curvature_full_m_inv=9.0, curvature_strike_m_inv=9.0)
    q4, _, r4 = score_candidate(m4, expect_obstacle_collision=False)
    q9, _, r9 = score_candidate(m9, expect_obstacle_collision=False)
    assert q4 and q9
    # curv_cost(9) - curv_cost(4) = (4.20*2.25 + 1.80*1.5^2) - 4.20*1.0 = 13.50 - 4.20 = 9.30
    assert np.isclose(r9 - r4, 9.30, atol=1e-6)

    # Higher strike curl increases curv_eff more with 0.55/0.45 vs equal weights.
    high_strike = _metrics(curvature_full_m_inv=4.0, curvature_strike_m_inv=8.0)
    high_full = _metrics(curvature_full_m_inv=8.0, curvature_strike_m_inv=4.0)
    _, _, r_strike = score_candidate(high_strike, expect_obstacle_collision=False)
    _, _, r_full = score_candidate(high_full, expect_obstacle_collision=False)
    assert r_strike < r_full

    # max_curvature enforces crisp cap in clear/avoidance scenes, while preserving wraps <= 18 m^-1.
    too_curvy = _metrics(curvature_full_m_inv=11.0, curvature_strike_m_inv=10.0)
    q_cap_reject, obj_cap_reject, _ = score_candidate(
        too_curvy, expect_obstacle_collision=False, max_curvature=10.0,
    )
    assert not q_cap_reject and obj_cap_reject > 20.0

    wrap_ok = _metrics(obs_hit=True, first_obs_t_s=1.35, hit_time_s=1.42,
                       curvature_full_m_inv=12.0, curvature_strike_m_inv=10.0)
    wrap_lo = _metrics(obs_hit=True, first_obs_t_s=1.35, hit_time_s=1.42,
                       curvature_full_m_inv=8.0, curvature_strike_m_inv=6.0)
    q_w1, _, r_w1 = score_candidate(wrap_ok, expect_obstacle_collision=True, max_curvature=10.0)
    q_w2, _, r_w2 = score_candidate(wrap_lo, expect_obstacle_collision=True, max_curvature=10.0)
    assert q_w1 and q_w2
    # curv_eff: 11.1 vs 7.1 -> diff = 0.35 * (4.0 / 4.0) = 0.35
    assert np.isclose(r_w1 - r_w2, 0.35, atol=1e-6)
