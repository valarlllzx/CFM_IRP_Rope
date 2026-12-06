import numpy as np
import torch

from datasets.dataset import Normalizer
from models.initial_cfm import InitialCFM
from models.policy import Policy


def test_paper_cfm_parameter_count_matches_11_32m():
    model = InitialCFM(width=512, action_dim=21, goal_dim=5, blocks=6, goal_bands=0)
    params = sum(p.numel() for p in model.parameters())
    assert 11_250_000 <= params <= 11_400_000


def test_initial_cfm_fits_a_small_sample_and_samples_conditionally():
    torch.set_num_threads(1)
    torch.manual_seed(11)
    generator = torch.Generator().manual_seed(619)
    model = InitialCFM(width=48, action_dim=21, goal_dim=5)
    fixed = torch.randn((1, 21), generator=generator) * 0.4
    data = {"goal": torch.zeros((64, 5)), "action": fixed.expand(64, -1)}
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


def test_initial_cfm_is_goal_only_and_deterministic():
    model = InitialCFM(width=32, action_dim=21, goal_dim=5)
    data = {"goal": torch.zeros((2, 5)), "action": torch.zeros((2, 21))}
    generator = torch.Generator().manual_seed(4)
    a = model.sample(data, generator, 8)
    b = model.sample(data, torch.Generator().manual_seed(4), 8)
    assert a.shape == (2, 21)
    np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_initial_cfm_obstacle_slot_is_optional():
    model = InitialCFM(width=32, action_dim=21, goal_dim=5, obstacle_dim=6)
    data = {"goal": torch.zeros((2, 5)), "obstacle": torch.zeros((2, 6)), "action": torch.zeros((2, 21))}
    assert model.encode(data).shape == (2, 37)
    assert model.sample(data, torch.Generator().manual_seed(3), 4).shape == (2, 21)
    plain = InitialCFM(width=32, action_dim=21, goal_dim=5)
    assert plain.encode({"goal": torch.zeros((2, 5))}).shape == (2, 5)


def test_policy_wraps_initial_cfm_for_sampling():
    rows = {"goal": torch.zeros((4, 5)), "action": torch.ones((4, 21))}
    model = InitialCFM(width=24, action_dim=21, goal_dim=5)
    policy = Policy(model.eval(), Normalizer.fit(rows), "initial")
    out = policy.propose({"goal": np.zeros(5)}, torch.Generator().manual_seed(5), 4, count=3)
    assert out.shape == (3, 21)
    np.testing.assert_array_equal(out, policy.propose({"goal": np.zeros(5)},
                                                      torch.Generator().manual_seed(5), 4, count=3))


def test_4d_normalizer_preserves_unit_direction_and_heun_endpoint():
    class TimeField(torch.nn.Module):
        action_dim = 3

        def forward(self, state, time, condition):
            return time.expand_as(state)

    rows = {"goal": torch.tensor([[1.0, 2.0, 1.5, 1.0, 0.0],
                                  [2.0, 2.0, 2.5, 0.0, 1.0]]),
            "action": torch.zeros(2, 3)}
    encoded = Normalizer.fit(rows).encode(rows)
    torch.testing.assert_close(encoded["goal"][:, 3:], rows["goal"][:, 3:])
    model = InitialCFM(width=16, action_dim=3, goal_dim=5, solver="heun")
    assert len(model.field.residual) == 6
    model.field = TimeField()
    noise = torch.randn(2, 3, generator=torch.Generator().manual_seed(19))
    actual = model.sample(encoded, torch.Generator().manual_seed(19), 2)
    torch.testing.assert_close(actual, noise + 0.5)


def test_initial_cfm_temperature_scales_initial_noise():
    class ZeroField(torch.nn.Module):
        action_dim = 4

        def forward(self, state, time, condition):
            return torch.zeros_like(state)

    model = InitialCFM(width=16, action_dim=4, goal_dim=5, temperature=0.5)
    model.field = ZeroField()
    batch = {"goal": torch.zeros(3, 5)}
    noise = torch.randn((3, 4), generator=torch.Generator().manual_seed(7))
    sampled = model.sample(batch, torch.Generator().manual_seed(7), 4)
    torch.testing.assert_close(sampled, noise * 0.5)
