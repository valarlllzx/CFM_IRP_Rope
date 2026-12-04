"""Compact history aggregation shared by the two v4 experiments."""

import torch
from torch import nn

from models.flow_matching import mlp
from scripts.diagnosis_v4.history_data import MAX_HISTORY


class HistoryEncoder(nn.Module):
    """Read the causal prefix at its last valid token."""

    def __init__(self, trajectory_size, scalar_size):
        super().__init__()
        self.trajectory = mlp(trajectory_size, 64, 48)
        self.token = mlp(48 + scalar_size, 64, 64)
        self.position = nn.Parameter(torch.zeros(MAX_HISTORY, 64))
        self.attention = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=.05, batch_first=True, norm_first=True)
        self.norm = nn.LayerNorm(64)

    def forward(self, trajectories, scalars, length):
        tokens = self.token(torch.cat((self.trajectory(trajectories), scalars), dim=-1))
        steps = torch.arange(tokens.shape[1], device=length.device)
        tokens = self.attention(tokens + self.position[:tokens.shape[1]], src_key_padding_mask=steps >= length[:, None])
        return self.norm(tokens[torch.arange(len(length), device=length.device), length - 1])
