"""1-D convolutional encoder over a fixed 64-frame tip trajectory."""

from torch import nn

from models.flow_matching import mlp


class TemporalTrajectoryEncoder(nn.Module):
    """Aggregate neighboring frames while retaining their position in the swing.

    The trajectory is always 64 frames, so the second convolution's output
    length is fixed at 16 (64 -> 32 -> 16). Input shape is ``(N, 64, channels)``.
    """

    def __init__(self, channels=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 48, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(48, 48, 5, stride=2, padding=2), nn.SiLU(),
            nn.Flatten(start_dim=1), mlp(48 * 16, 44, 64),
        )

    def forward(self, trajectory):
        return self.network(trajectory.transpose(1, 2))
