import numpy as np

from scripts.chain_experiment.task import feedback, measure


def sample():
    tip = np.array([[0., 0., 0.], [1., 0., 0.], [1.2, 0., 0.]])
    tcp = np.array([[0., 0., 0.], [.9, 0., 0.], [.64, 0., 0.]])
    return {"tip_trajectory": tip, "tcp_trajectory": tcp, "times": np.array([0., .1, .2])}


def test_far_hit_requires_eligibility_on_the_hit_frame():
    result = sample()
    ordinary = measure(result, np.array([1., 0., 0.]), "ordinary")
    far = measure(result, np.array([1., 0., 0.]), "far")
    assert ordinary["success"] and not far["success"] and not far["far_success"]
    assert np.isclose(far["strict_error_m"], 0.2)
    hit = measure(result, np.array([1.21, 0., 0.]), "far")
    assert hit["success"] and hit["frame"] == 2


def test_relative_feedback_invariant_to_common_translation():
    result = sample()
    shifted = dict(result, tip_trajectory=result["tip_trajectory"] + [1., -2., 3.],
                   tcp_trajectory=result["tcp_trajectory"] + [1., -2., 3.])
    np.testing.assert_allclose(feedback(result), feedback(shifted), atol=1e-12)
