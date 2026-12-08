import numpy as np

from envs.config import config
from envs.rope_bench import RopeBench
from scripts.rope_bench import metrics


def test_driven_rope_bench_measures_tension_and_wave_arrival():
    settings = config("env")
    result = RopeBench(settings, "recoil").run()
    summary = metrics("recoil", result, settings)
    assert result["completed"]
    assert 0.5 < summary["first_mobile_edge_load_at_start_n"] < 1.0
    assert np.isnan(result["signed_edge_load_n"][:, 0]).all()
    assert np.all(np.diff(summary["curvature_arrival_s_near_mid_far"]) > 0)
    assert 0.11 < summary["stage_travel_m"] < 0.13


def test_free_rope_drop_releases_a_slack_centerline_without_pins():
    settings = config("env")
    result = RopeBench(settings, "free_drop").run()
    summary = metrics("free_drop", result, settings)
    assert result["completed"]
    assert 0.3 < result["first_contact_s"]["ground"] < 0.6
    assert summary["initial_chord_ratio"] < 0.75
    assert np.isfinite(result["signed_edge_load_n"]).all()
    lengths = np.linalg.norm(np.diff(result["rope_m"][0], axis=0), axis=1)
    np.testing.assert_allclose(lengths, settings["length"] / settings["links"], atol=1e-12)


def test_signed_edge_load_matches_the_weight_of_a_hanging_rope():
    settings = config("env") | {"mass": 0.025}
    result = RopeBench(settings, "recoil").run()
    loads = result["signed_edge_load_n"][0, 1:]
    expected = np.arange(settings["links"] - 1, 0, -1) * settings["mass"] * settings["gravity"]
    np.testing.assert_allclose(loads, expected / (settings["links"] - 1), atol=5e-5)


def test_ground_stack_keeps_link_lengths_and_detects_self_contact():
    settings = config("env")
    result = RopeBench(settings, "ground_stack").run()
    summary = metrics("ground_stack", result, settings)
    assert result["completed"]
    assert result["first_contact_s"]["self"] is not None
    assert result["first_contact_s"]["ground"] is not None
    assert summary["max_segment_strain"] < 1e-12
