import torch

from scripts.diagnosis_v4.history_cfm import HistoryCFM
from scripts.diagnosis_v4.history_dynamics import AdaptiveDynamics
from scripts.diagnosis_v4.history_models import HistoryEncoder


def test_history_attention_ignores_right_padding():
    torch.set_num_threads(1)
    model = HistoryEncoder(12, 3).eval()
    data = torch.randn(2, 4, 12)
    state = torch.randn(2, 4, 3)
    length = torch.tensor([1, 3])
    updated = data.clone()
    updated[0, 1:] *= 25
    updated[1, 3:] *= 25
    with torch.no_grad():
        torch.testing.assert_close(model(data, state, length), model(updated, state, length))


def test_last_only_dynamics_does_not_read_measured_transitions():
    model = AdaptiveDynamics().eval()
    batch = {"length": torch.tensor([3]), "traces": torch.randn(1, 4, 576), "scalars": torch.randn(1, 4, 36)}
    altered = {key: value.clone() for key, value in batch.items()}
    altered["traces"][:, :2] *= 20
    altered["traces"][:, 2, 192:] *= 20
    altered["scalars"][:, 2, 18:] *= 20
    torch.testing.assert_close(model.encode(batch, True), model.encode(altered, True))


def test_history_cfm_fourier_velocity_is_an_eighteen_dimensional_residual():
    model = HistoryCFM().eval()
    batch = {"length": torch.tensor([1, 4]), "trajectory": torch.randn(2, 4, 192),
             "scalars": torch.randn(2, 4, 25), "anchor": torch.randn(2, 18), "goal": torch.randn(2, 3),
             "quality": torch.full((2, 1), .5)}
    ctx = model.context(batch, "history")
    result = model.velocity(torch.randn(2, 18), torch.full((2, 1), .4), ctx)
    assert result.shape == (2, 18)
    assert result.isfinite().all()
