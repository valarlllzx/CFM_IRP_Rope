import numpy as np

from datasets.build_trace_dense import source_candidates, source_hits, workspace_bounds
from datasets.build_workspace import region_mask
from envs.config import config
from envs.trajectory import ActionSpace


def test_candidate_screen_keeps_closest_original_goal_for_each_action():
    action = np.arange(18, dtype=np.float32)
    group = dict(action=np.stack([action, action, action + 1]), tip64=np.zeros((3, 64, 3)),
                 goal=np.array([[0.02, 0, 0], [0.01, 0, 0], [0.04, 0, 0]]))
    hits, counts = source_hits(group, 0.03)
    assert counts == {"source_rows": 3, "source_hits": 2, "unique_hits": 1}
    assert hits[action.tobytes()][1] == 1


def test_source_candidates_keeps_swings_beyond_original_mining_goal():
    settings = config("dataset")
    space = ActionSpace(5)
    rng = np.random.default_rng(7)
    actions = np.stack([space.sample(rng).astype(np.float32) for _ in range(3)])
    # Construct tip64 trajectories far from the stored "original" goal (0.99, 0.99, 0.99),
    # inside the train spatial region, with sufficient displacement and speed.
    t = np.linspace(0.0, 1.0, 64)[:, None]
    tips = np.zeros((3, 64, 3), dtype=np.float32)
    # Find a point inside region_mask("train")
    probe = np.array([[-0.3, -0.2, 0.4], [-0.4, -0.3, 0.5], [-0.2, -0.4, 0.6]], dtype=np.float32)
    for x in np.linspace(-0.7, 0.1, 15):
        for y in np.linspace(-0.7, 0.3, 15):
            for z in np.linspace(0.2, 0.9, 10):
                pt = np.array([[x, y, z]], dtype=np.float32)
                if region_mask(pt, "train", settings)[0]:
                    probe[:] = pt[0]
                    break
            else:
                continue
            break
        else:
            continue
        break
    for i in range(3):
        tips[i, 30:] = probe[i]
        tips[i, :30] = probe[i] - np.array([0.0, 0.3, 0.0], dtype=np.float32) * (1.0 - t[:30] / t[30])
    group = dict(
        action=actions,
        tip64=tips,
        goal=np.full((3, 3), 0.99, dtype=np.float32),
    )
    bounds = workspace_bounds(probe, settings["trace"]["workspace_quantiles"])
    assert bounds[0, 2] <= 0.03 and bounds[1, 2] <= 1.25
    bounds = np.array([[-1.5, -1.5, 0.0], [1.5, 1.5, 1.5]], dtype=float)
    candidates, counts = source_candidates(group, "train", bounds, settings, max_actions=2)
    assert counts["unique_actions"] == 3
    assert len(candidates) <= 2 and len(candidates) >= 1
