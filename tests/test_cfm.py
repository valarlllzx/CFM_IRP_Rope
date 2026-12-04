import numpy as np
import torch

from datasets.dataset import Normalizer
from models.initial_cfm import InitialCFM
from models.policy import Policy
from models.refinement_cfm import FEATURES, RefinementCFM


def test_initial_cfm_can_fit_a_small_sample_and_sample_conditionally():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    generator = torch.Generator().manual_seed(619)
    model = InitialCFM(width=48)
    fixed = torch.randn((1, 12), generator=generator) * 0.4
    data = {"goal": torch.zeros((64, 3)), "action": fixed.expand(64, -1)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = model.loss(data, torch.Generator().manual_seed(22)).item()
    for _ in range(300):
        optimizer.zero_grad()
        model.loss(data, generator).backward()
        optimizer.step()
    end = model.loss(data, torch.Generator().manual_seed(22)).item()
    generated = model.sample(data, torch.Generator().manual_seed(57), 16)
    assert end < start * 0.25
    assert (generated - fixed).square().mean() < 0.05


def test_refinement_full_feedback_shape_and_determinism():
    model = RefinementCFM(width=32)
    arrays = {"goal": np.zeros(3), "previous": np.zeros(12),
              "trajectory": np.zeros((64, 3)), "error": np.zeros(3)}
    rows = {key: torch.zeros((2, *value.shape)) for key, value in arrays.items()}
    rows["action"] = torch.ones(2, 12)
    policy = Policy(model, Normalizer.fit(rows), FEATURES["full"], "refine")
    a = policy.propose(arrays, torch.Generator().manual_seed(4), 16, count=3)
    b = policy.propose(arrays, torch.Generator().manual_seed(4), 16, count=3)
    assert a.shape == (3, 12)
    np.testing.assert_array_equal(a, b)
