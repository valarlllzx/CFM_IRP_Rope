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


class ObstacleSetEncoder(nn.Module):
    """Permutation-invariant DeepSets encoder over (B, K, D) obstacle slot features."""

    def __init__(self, slot_dim=11, embed_dim=64, hidden_dim=None):
        super().__init__()
        hidden_dim = embed_dim if hidden_dim is None else hidden_dim
        if slot_dim < 1 or embed_dim < 1 or hidden_dim < 1:
            raise ValueError("obstacle encoder dimensions must be positive")
        self.slot_dim = slot_dim
        self.embed_dim = embed_dim
        self.phi = mlp(slot_dim, hidden_dim, hidden_dim)
        self.rho = mlp(2 * hidden_dim, embed_dim, embed_dim)

    def forward(self, obstacle):
        if obstacle.ndim != 3 or obstacle.shape[-1] != self.slot_dim:
            raise ValueError(
                f"expected (B, K, {self.slot_dim}) obstacle tensor, got {tuple(obstacle.shape)}"
            )
        if obstacle.shape[1] == 0:
            return obstacle.new_zeros((obstacle.shape[0], self.embed_dim))
        mask = (obstacle[..., :1] > 0.5).to(obstacle.dtype)
        hidden = self.phi(obstacle) * mask
        mean_pool = hidden.sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        has_any = mask.sum(dim=1) > 0
        max_raw = hidden.masked_fill(mask == 0, -1e9).max(dim=1).values
        max_pool = torch.where(has_any, max_raw, torch.zeros_like(max_raw))
        return self.rho(torch.cat((mean_pool, max_pool), dim=-1))


class InitialCFM(ConditionalFlow):
    """Global CFM over the whole swing, conditioned on g = (p*, cos theta*, sin theta*).

    Matches Point It, Strike It Sec. IV-B2: 6 adaLN-Zero blocks of width 512 (~11.32 M params),
    goal conditioning injected into every block, uniform flow time s ~ U[0, 1], and 50 Euler steps.
    """

    def __init__(self, width=512, action_dim=21, obstacle_dim=0, *, blocks=6, goal_dim=5,
                 goal_bands=0, solver="euler", time_logit_mean=None, condition_dropout=0.0,
                 guidance=1.0, temperature=1.0, obstacle_mode="flat", obstacle_slots=0,
                 obstacle_embed_dim=64, obstacle_dropout=0.0):
        super().__init__()
        if blocks < 1 or goal_bands < 0 or goal_dim < 3 or solver not in ("heun", "euler"):
            raise ValueError("invalid CFM depth, goal dim, Fourier bands or solver")
        if not 0 <= condition_dropout < 1 or (guidance != 1 and not condition_dropout):
            raise ValueError("guided sampling requires training with conditional dropout")
        if not 0 <= obstacle_dropout < 1:
            raise ValueError("obstacle_dropout must be in [0, 1)")
        if temperature <= 0:
            raise ValueError("sampling temperature must be positive")
        if obstacle_mode not in ("flat", "set"):
            raise ValueError(f"unsupported obstacle_mode: {obstacle_mode}")
        if obstacle_dim < 0 or obstacle_slots < 0 or obstacle_embed_dim < 1:
            raise ValueError("invalid obstacle conditioning dimensions")
        if obstacle_mode == "set" and obstacle_dim == 0:
            if obstacle_slots > 0:
                obstacle_dim = 11
            else:
                raise ValueError("set obstacle mode requires positive obstacle_dim or obstacle_slots")
        self.goal_dim = goal_dim
        self.solver = solver
        self.time_logit_mean = time_logit_mean
        self.condition_dropout = condition_dropout
        self.guidance = guidance
        self.temperature = temperature
        self.obstacle_dim = obstacle_dim
        self.obstacle_mode = obstacle_mode
        self.obstacle_slots = obstacle_slots
        self.obstacle_embed_dim = obstacle_embed_dim
        self.obstacle_dropout = obstacle_dropout
        if goal_bands:
            self.goal = FourierGoal(width, goal_bands, goal_dim=goal_dim)
            condition = width
        else:
            self.goal = nn.Identity()
            condition = goal_dim
        if obstacle_dim:
            if obstacle_mode == "set":
                self.obstacle = ObstacleSetEncoder(
                    slot_dim=obstacle_dim, embed_dim=obstacle_embed_dim
                )
                condition += obstacle_embed_dim
            else:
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
            obstacle = batch["obstacle"]
            if self.obstacle_mode == "set" and self.obstacle_slots and obstacle.ndim == 3:
                if obstacle.shape[1] != self.obstacle_slots:
                    raise ValueError(
                        f"expected {self.obstacle_slots} obstacle slots, got {obstacle.shape[1]}"
                    )
            parts.append(self.obstacle(obstacle))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def _drop_obstacle(self, obstacle, generator):
        """Zero the whole obstacle set for a random per-sample fraction of the batch."""
        keep = torch.rand((len(obstacle), 1, 1), device=obstacle.device,
                          generator=generator) >= self.obstacle_dropout
        return obstacle * keep.to(obstacle.dtype)

    def loss(self, batch, generator):
        """Flow-matching loss with optional obstacle-only condition dropout.

        ``obstacle_dropout`` zeroes the obstacle slots for a random fraction of the
        batch while keeping the goal intact. This forces the velocity field to rely
        on obstacle geometry when it is present instead of ignoring it, without
        destroying goal conditioning the way whole-condition dropout would.
        """
        if self.training and self.obstacle_dropout and self.obstacle_dim and "obstacle" in batch:
            batch = dict(batch)
            batch["obstacle"] = self._drop_obstacle(batch["obstacle"], generator)
        return super().loss(batch, generator)
