"""Forward models for both method lines.

``DistanceScorer`` (Part 1): (action, goal) -> predicted closest distance.
``ForwardProxy`` (Part 1): action -> world tip trajectory, no history.
Both rank the single-shot candidates before one is executed; the scalar
scorer is the deployed default because predicting one number is far more
reliable than predicting a 64x3 trajectory.

``DeltaDynamics`` (Part 2): (anchor action, anchor world tip trajectory,
candidate delta) -> world trajectory *change*. Scoring a candidate is then
pure geometry: ``min_t || T_anchor + dT_hat - goal ||``.

Normalization is fixed and physical, never fitted per frame. v3 standardized
every frame independently; frame 0 has a standard deviation of ~1.3e-5 m, so
a short rope was scaled by ~4735 sigma and needed a +-6 clip patch. Here
trajectories are split into scale-free pieces and the output is scaled by one
constant, so that failure mode cannot occur and no clip patch is needed.
"""

import numpy as np
import torch
from torch import nn

from models.flow_matching import mlp
from models.trajectory_encoder import TemporalTrajectoryEncoder


NOMINAL_LENGTH = 0.60
ACTION_SCALE = 2.0
OUTPUT_SCALE = 0.1
FRAMES = 64
MAX_DISTANCE = 0.6


def split_trajectory(tip, length=NOMINAL_LENGTH):
    """Scale-free shape plus anchor position for a world tip trajectory."""
    tip = torch.as_tensor(tip, dtype=torch.float32)
    return (tip - tip[:, :1]) / length, tip[:, 0] / length


def _float(value):
    return torch.from_numpy(np.asarray(value, dtype=np.float32))


class DistanceScorer(nn.Module):
    """Part 1 selector: predicts the closest tip-to-goal distance (metres).

    The plan allows either a trajectory proxy or a direct distance predictor.
    The trajectory proxy needs ~21 cm accuracy to rank candidates near a 3 cm
    threshold and fails to order them; a scalar regression reaches ~13 cm RMSE
    with a strong monotone relation, so this is what Part 1 ships with.
    """

    def __init__(self, action_dim=12, width=256):
        super().__init__()
        self.action_dim = action_dim
        self.width = width
        self.network = mlp(action_dim + 3, width, width, width, 1)

    def forward(self, action, goal):
        action = torch.as_tensor(action, dtype=torch.float32)
        goal = torch.as_tensor(goal, dtype=torch.float32)
        if goal.ndim == 1:
            goal = goal.unsqueeze(0).expand(len(action), -1)
        inputs = torch.cat((action / ACTION_SCALE, goal / NOMINAL_LENGTH), dim=-1)
        return torch.sigmoid(self.network(inputs).squeeze(-1)) * MAX_DISTANCE


class ForwardProxy(nn.Module):
    """Part 1 proxy: whole swing -> predicted world tip trajectory in metres.

    Predicts the residual from a stored mean swing rather than the absolute
    trajectory: the swing's overall shape is nearly constant, so most of the
    64x3 target is a constant offset that wastes capacity. The mean is a
    buffer, so it travels with the checkpoint.
    """

    def __init__(self, action_dim=12, width=256):
        super().__init__()
        self.action_dim = action_dim
        self.width = width
        self.register_buffer("mean_trajectory", torch.zeros(FRAMES, 3))
        self.network = mlp(action_dim, width, width, width, 3 * FRAMES)

    def forward(self, action):
        residual = self.network(action / ACTION_SCALE).reshape(-1, FRAMES, 3)
        return self.mean_trajectory.unsqueeze(0) + residual * OUTPUT_SCALE


class DeltaDynamics(nn.Module):
    """Part 2 dynamics: predicts ``T_{t+1} - T_t`` in world coordinates."""

    def __init__(self, action_dim=18, width=256, length=NOMINAL_LENGTH):
        super().__init__()
        self.action_dim = action_dim
        self.width = width
        self.length = length
        self.shape_encoder = TemporalTrajectoryEncoder(3)
        self.anchor_encoder = mlp(3, 32, 32)
        condition = action_dim + 64 + 32 + action_dim
        self.network = mlp(condition, width, width, 3 * FRAMES)

    def forward(self, previous, tip, delta):
        shape, anchor = split_trajectory(tip, self.length)
        hidden = torch.cat((previous, self.shape_encoder(shape), self.anchor_encoder(anchor), delta), dim=-1)
        return self.network(hidden).reshape(-1, FRAMES, 3) * OUTPUT_SCALE


@torch.inference_mode()
def distance_cost(model, actions, goal):
    """Predicted closest distance for each action (metres)."""
    return model(_float(actions), _float(goal)).numpy()


@torch.inference_mode()
def proxy_cost(model, actions, goal):
    """Predicted closest tip-to-goal distance for each whole-swing action."""
    world = model(_float(actions))
    return torch.linalg.norm(world - torch.as_tensor(goal, dtype=torch.float32),
                             dim=-1).min(dim=-1).values.numpy()


@torch.inference_mode()
def dynamics_cost(model, anchor_action, anchor_tip, moves, limits, goal):
    """Predicted closest tip-to-goal distance for each candidate delta."""
    anchor = _float(anchor_action)
    moves = _float(moves)
    tip = torch.as_tensor(anchor_tip, dtype=torch.float32).unsqueeze(0).expand(len(moves), -1, -1)
    world = tip + model(anchor.unsqueeze(0).expand(len(moves), -1) / ACTION_SCALE, tip,
                        (moves - anchor) / _float(limits))
    return torch.linalg.norm(world - torch.as_tensor(goal, dtype=torch.float32),
                             dim=-1).min(dim=-1).values.numpy()
