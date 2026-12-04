from torch import nn
from torch.nn.functional import mse_loss

from models.flow_matching import mlp
from models.refinement_cfm import FeedbackEncoder


class Regression(nn.Module):
    def __init__(self, width=128, feedback="goal", action_dim=12, trajectory_channels=3, error_dim=3):
        super().__init__()
        self.encode = FeedbackEncoder(feedback, action_dim, trajectory_channels, error_dim)
        self.output = mlp(self.encode.width, width, width, width, action_dim)

    def forward(self, batch):
        return self.output(self.encode(batch))

    def loss(self, batch, generator):
        return mse_loss(self(batch), batch["action"])

    def sample(self, batch, generator, steps):
        return self(batch)
