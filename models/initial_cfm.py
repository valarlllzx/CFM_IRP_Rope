"""One-shot global CFM over the whole swing, conditioned on 4D or 3D goal."""

import torch
from torch import nn

from models.flow_matching import ConditionalFlow, VelocityField, mlp


class FourierGoal(nn.Module):
    """Cartesian coordinates plus spatial Fourier features (optional legacy mode)."""

    def __init__(self, width, bands, goal_dim=3):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * 2 ** torch.arange(bands, dtype=torch.float32))
        self.network = mlp(goal_dim + 2 * goal_dim * bands, width, width)

    def forward(self, goal):
        angle = goal.unsqueeze(-1) * self.frequencies
        return self.network(torch.cat((goal, angle.sin().flatten(1), angle.cos().flatten(1)), dim=1))


class InitialCFM(ConditionalFlow):
    """Global CFM over the whole swing, conditioned on g = (p*, cos theta*, sin theta*).

    Matches Point It, Strike It Sec. IV-B2: 6 adaLN-Zero blocks of width 512 (~11.32 M params),
    goal conditioning injected into every block, uniform flow time s ~ U[0, 1], and 50 Euler steps.
    """

    def __init__(self, width=512, action_dim=21, obstacle_dim=0, *, blocks=6, goal_dim=5,
                 goal_bands=0, solver="euler", time_logit_mean=None, condition_dropout=0.0,
                 guidance=1.0, temperature=1.0):
        super().__init__()
        if blocks < 1 or goal_bands < 0 or goal_dim < 3 or solver not in ("heun", "euler"):
            raise ValueError("invalid CFM depth, goal dim, Fourier bands or solver")
        if not 0 <= condition_dropout < 1 or (guidance != 1 and not condition_dropout):
            raise ValueError("guided sampling requires training with conditional dropout")
        if temperature <= 0:
            raise ValueError("sampling temperature must be positive")
        self.goal_dim = goal_dim
        self.solver = solver
        self.time_logit_mean = time_logit_mean
        self.condition_dropout = condition_dropout
        self.guidance = guidance
        self.temperature = temperature
        self.obstacle_dim = obstacle_dim
        if goal_bands:
            self.goal = FourierGoal(width, goal_bands, goal_dim=goal_dim)
            condition = width
        else:
            self.goal = nn.Identity()
            condition = goal_dim
        if obstacle_dim:
            self.obstacle = mlp(obstacle_dim, 32, 32)
            condition += 32
        self.field = VelocityField(condition, width, action_dim, blocks=blocks)

    def encode(self, batch):
        goal = batch["goal"]
        if goal.shape[-1] != self.goal_dim:
            raise ValueError(f"expected {self.goal_dim}-D goal, got {goal.shape[-1]}-D")
        parts = [self.goal(goal)]
        if self.obstacle_dim:
            if "obstacle" not in batch:
                raise KeyError("this model was built with obstacle_dim but the batch has no 'obstacle' field")
            parts.append(self.obstacle(batch["obstacle"]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
