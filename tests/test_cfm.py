import numpy as np
import torch

from datasets.dataset import Normalizer
from models.delta_dynamics import (ACTION_SCALE, OUTPUT_SCALE, DeltaDynamics, dynamics_cost,
                                   proxy_cost, split_trajectory)
from models.initial_cfm import InitialCFM
from models.policy import Policy


def test_initial_cfm_fits_a_small_sample_and_samples_conditionally():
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


def test_initial_cfm_is_goal_only_and_deterministic():
    model = InitialCFM(width=32, action_dim=18)
    data = {"goal": torch.zeros((2, 3)), "action": torch.zeros((2, 18))}
    generator = torch.Generator().manual_seed(4)
    a = model.sample(data, generator, 8)
    b = model.sample(data, torch.Generator().manual_seed(4), 8)
    assert a.shape == (2, 18)
    np.testing.assert_array_equal(a.numpy(), b.numpy())


def test_initial_cfm_obstacle_slot_is_optional():
    model = InitialCFM(width=32, action_dim=12, obstacle_dim=6)
    data = {"goal": torch.zeros((2, 3)), "obstacle": torch.zeros((2, 6)), "action": torch.zeros((2, 12))}
    assert model.encode(data).shape == (2, 64)
    assert model.sample(data, torch.Generator().manual_seed(3), 4).shape == (2, 12)
    plain = InitialCFM(width=32, action_dim=12)
    assert plain.encode({"goal": torch.zeros((2, 3))}).shape == (2, 32)


def test_policy_wraps_initial_cfm_for_sampling():
    rows = {"goal": torch.zeros((4, 3)), "action": torch.ones((4, 12))}
    model = InitialCFM(width=24, action_dim=12)
    policy = Policy(model.eval(), Normalizer.fit(rows), "initial")
    out = policy.propose({"goal": np.zeros(3)}, torch.Generator().manual_seed(5), 4, count=3)
    assert out.shape == (3, 12)
    np.testing.assert_array_equal(out, policy.propose({"goal": np.zeros(3)},
                                                      torch.Generator().manual_seed(5), 4, count=3))


def test_delta_dynamics_shapes_and_physical_normalization():
    model = DeltaDynamics(action_dim=18)
    previous = torch.zeros((3, 18))
    tip = torch.randn((3, 64, 3)) * 0.1 + 0.5
    delta = torch.randn((3, 18)) * 0.1
    prediction = model(previous, tip, delta)
    assert prediction.shape == (3, 64, 3)
    # The prediction is a trajectory *change*, so it must be small relative to
    # the trajectory itself and never explode when the input is scaled down.
    shape, anchor = split_trajectory(tip)
    assert torch.isfinite(prediction).all()
    assert torch.abs(prediction).mean() < 1.0
    assert shape.shape == (3, 64, 3) and anchor.shape == (3, 3)
    # A short rope only shrinks the trajectory: no per-frame statistics, so no
    # sigma blow-up and no clip patch is needed.
    short = tip * 0.5
    assert torch.isfinite(model(previous, short, delta)).all()


def test_delta_dynamics_cost_is_monotone_in_predicted_distance():
    model = DeltaDynamics(action_dim=18)
    tip = np.zeros((64, 3))
    limits = np.ones(18) * 0.12
    near = dynamics_cost(model, np.zeros(18), tip, np.zeros((1, 18)), limits, [0.0, 0.0, 0.0])
    far = dynamics_cost(model, np.zeros(18), tip, np.zeros((1, 18)), limits, [5.0, 0.0, 0.0])
    assert near.shape == (1,) and far.shape == (1,)
    assert far[0] > near[0]


def test_distance_scorer_accepts_single_goal_and_many_actions():
    from models.delta_dynamics import DistanceScorer, distance_cost
    model = DistanceScorer(action_dim=12, width=32)
    costs = distance_cost(model, np.zeros((5, 12)), [0.1, 0.0, 0.5])
    assert costs.shape == (5,)
    assert np.all(costs >= 0) and np.all(costs <= 0.6)


def test_trajectory_proxy_predicts_absolute_positions():
    from models.delta_dynamics import ForwardProxy
    model = ForwardProxy(action_dim=12, width=32)
    with torch.no_grad():
        model.mean_trajectory.add_(0.4)
        out = model(torch.zeros((3, 12)))
    assert out.shape == (3, 64, 3)
    # The mean buffer is an absolute position, so the output must stay near it
    # rather than being squashed by the delta-only OUTPUT_SCALE.
    assert out.abs().mean() > 0.3


def test_listwise_loss_prefers_nearer_actions_in_each_goal():
    from scripts.train_proxy import listwise_loss
    distances = torch.tensor([0.01, 0.05, 0.05, 0.01])
    goals = torch.tensor([0, 1, 0, 1])
    assert listwise_loss(distances, distances, goals, 0.02) < listwise_loss(-distances, distances, goals, 0.02)


def test_length_proxy_preserves_nominal_and_uses_response():
    from models.delta_dynamics import ForwardProxy, LengthForwardProxy
    model = LengthForwardProxy(18, 16, 0.6)
    actions = torch.randn(3, 18)
    model.slope[-1].fill_(1)
    nominal = ForwardProxy.forward(model, actions)
    torch.testing.assert_close(model(actions, 0.6), nominal)
    torch.testing.assert_close(model(actions, 0.54), nominal - 0.06)


def test_goal_scaling_and_heun_endpoint():
    class TimeField(torch.nn.Module):
        action_dim = 3

        def forward(self, state, time, condition):
            return time.expand_as(state)

    rows = {"goal": torch.tensor([[0.6, 0., -0.3], [0., 0.3, 0.]]), "action": torch.zeros(2, 3)}
    encoded = Normalizer.fit(rows, goal_scale=0.6).encode(rows)
    torch.testing.assert_close(encoded["goal"], rows["goal"] / 0.6)
    model = InitialCFM(width=16, action_dim=3, solver="heun")
    assert len(model.field.residual) == 6
    model.field = TimeField()
    noise = torch.randn(2, 3, generator=torch.Generator().manual_seed(19))
    actual = model.sample(encoded, torch.Generator().manual_seed(19), 2)
    torch.testing.assert_close(actual, noise + 0.5)


def test_legacy_checkpoint_uses_original_solver_and_geometry(tmp_path):
    from models.policy import load_policy
    model = InitialCFM(24, 12, blocks=3, goal_bands=0, solver="euler", time_logit_mean=None)
    rows = {"goal": torch.randn(8, 3), "action": torch.randn(8, 12)}
    normalizer = Normalizer.fit(rows)
    path = tmp_path / "legacy.pt"
    torch.save(dict(width=24, action_dim=12, weights=model.state_dict(), normalizer=normalizer.stats), path)
    observation = {"goal": np.array([0., 0.3, 0.])}
    old = Policy(model.eval(), normalizer).propose(observation, torch.Generator().manual_seed(1), 4, 3)
    new = load_policy(path).propose(observation, torch.Generator().manual_seed(1), 4, 3)
    np.testing.assert_array_equal(old, new)


def test_initial_cfm_temperature_scales_initial_noise():
    class ZeroField(torch.nn.Module):
        action_dim = 4

        def forward(self, state, time, condition):
            return torch.zeros_like(state)

    model = InitialCFM(width=16, action_dim=4, temperature=0.5)
    model.field = ZeroField()
    batch = {"goal": torch.zeros(3, 3)}
    noise = torch.randn((3, 4), generator=torch.Generator().manual_seed(7))
    sampled = model.sample(batch, torch.Generator().manual_seed(7), 4)
    torch.testing.assert_close(sampled, noise * 0.5)
