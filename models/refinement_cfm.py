import torch
from torch import nn

from models.flow_matching import ConditionalFlow, VelocityField
from models.trajectory_encoder import TemporalTrajectoryEncoder, TrajectoryEncoder


FEATURES = {
    "goal": ("goal",),
    "previous": ("goal", "previous"),
    "error": ("goal", "previous", "error"),
    "full": ("goal", "previous", "trajectory", "error"),
    "quality_previous": ("goal", "previous", "quality"),
    "quality_error": ("goal", "previous", "error", "quality"),
    "quality_full": ("goal", "previous", "trajectory", "error", "quality"),
}
DIMENSIONS = {"goal": 3, "previous": 12, "trajectory": 64, "error": 3, "quality": 1}


class FeedbackEncoder(nn.Module):
    def __init__(self, feedback, action_dim=12, trajectory_channels=3, error_dim=3):
        super().__init__()
        self.features = FEATURES[feedback]
        dimensions = DIMENSIONS | {"previous": action_dim, "error": error_dim}
        self.width = sum(dimensions[key] for key in self.features)
        if "trajectory" in self.features:
            self.trajectory = TrajectoryEncoder(trajectory_channels)

    def forward(self, batch):
        return torch.cat([self.trajectory(batch[key]) if key == "trajectory" else batch[key]
                          for key in self.features], dim=-1)


class RefinementCFM(ConditionalFlow):
    def __init__(self, width=128, feedback="full", action_dim=12, trajectory_encoder="mlp",
                 trajectory_channels=3, error_dim=3):
        super().__init__()
        self.encode = FeedbackEncoder(feedback, action_dim, trajectory_channels, error_dim)
        self.field = VelocityField(self.encode.width, width, action_dim)
        if trajectory_encoder == "temporal":
            if "trajectory" not in self.encode.features:
                raise ValueError("the temporal encoder requires trajectory feedback")
            # Preserve the initialization of the shared velocity field in the comparison.
            self.encode.trajectory = TemporalTrajectoryEncoder(trajectory_channels)
        elif trajectory_encoder != "mlp":
            raise ValueError(f"unknown trajectory encoder {trajectory_encoder}")
