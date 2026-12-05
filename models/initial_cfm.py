"""Part 1: one-shot global action generation from the goal alone."""

import torch
from torch import nn

from models.flow_matching import ConditionalFlow, VelocityField, mlp


class FourierGoal(nn.Module):
    """Base-frame Cartesian coordinates in nominal rope lengths, plus spatial Fourier features."""

    def __init__(self, width, bands):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * 2 ** torch.arange(bands, dtype=torch.float32))
        self.network = mlp(3 + 6 * bands, width, width)

    def forward(self, goal):
        angle = goal.unsqueeze(-1) * self.frequencies
        return self.network(torch.cat((goal, angle.sin().flatten(1), angle.cos().flatten(1)), dim=1))


class InitialCFM(ConditionalFlow):
    """Global CFM over the whole swing, conditioned on the goal.

    ``obstacle_dim`` reserves an environment-conditioning slot. It is 0 by
    default, so the deployed model sees only the 3-D goal; enabling it feeds
    an obstacle encoding that is fused with the goal embedding. No history,
    action, trajectory or error fields are ever read here: Part 1 is strictly
    single-shot and open loop.
    """

    def __init__(self, width=512, action_dim=12, obstacle_dim=0, *, blocks=6, goal_bands=4,
                 solver="heun", time_logit_mean=0.7, condition_dropout=0.0, guidance=1.0,
                 temperature=1.0):
        super().__init__()
        if blocks < 1 or goal_bands < 0 or solver not in ("heun", "euler"):
            raise ValueError("invalid CFM depth, Fourier bands or solver")
        if not 0 <= condition_dropout < 1 or (guidance != 1 and not condition_dropout):
            raise ValueError("guided sampling requires training with conditional dropout")
        if temperature <= 0:
            raise ValueError("sampling temperature must be positive")
        self.solver = solver
        self.time_logit_mean = time_logit_mean
        self.condition_dropout = condition_dropout
        self.guidance = guidance
        self.temperature = temperature
        self.obstacle_dim = obstacle_dim
        condition = width if goal_bands else 32
        self.goal = FourierGoal(width, goal_bands) if goal_bands else mlp(3, 32, 32)
        if obstacle_dim:
            self.obstacle = mlp(obstacle_dim, 32, 32)
            condition += 32
        self.field = VelocityField(condition, width, action_dim, blocks=blocks)

    def encode(self, batch):
        parts = [self.goal(batch["goal"])]
        if self.obstacle_dim:
            if "obstacle" not in batch:
                raise KeyError("this model was built with obstacle_dim but the batch has no 'obstacle' field")
            parts.append(self.obstacle(batch["obstacle"]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
