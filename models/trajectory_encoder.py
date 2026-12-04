from torch import nn

from models.flow_matching import mlp


class TrajectoryEncoder(nn.Sequential):
    def __init__(self, channels=3):
        super().__init__(nn.Flatten(start_dim=1), mlp(64 * channels, 128, 128, 64))


class TemporalTrajectoryEncoder(nn.Module):
    """Aggregate neighboring frames while retaining their position in the swing."""

    def __init__(self, channels=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, 48, 7, stride=2, padding=3), nn.SiLU(),
            nn.Conv1d(48, 48, 5, stride=2, padding=2), nn.SiLU(),
            nn.Flatten(start_dim=1), mlp(48 * 16, 44, 64),
        )

    def forward(self, trajectory):
        return self.network(trajectory.transpose(1, 2))
