"""Part 1: one-shot global action generation from the goal alone."""

import torch

from models.flow_matching import ConditionalFlow, VelocityField, mlp


class InitialCFM(ConditionalFlow):
    """Global CFM over the whole swing, conditioned on the goal.

    ``obstacle_dim`` reserves an environment-conditioning slot. It is 0 by
    default, so the deployed model sees only the 3-D goal; enabling it feeds
    an obstacle encoding that is fused with the goal embedding. No history,
    action, trajectory or error fields are ever read here: Part 1 is strictly
    single-shot and open loop.
    """

    def __init__(self, width=128, action_dim=12, obstacle_dim=0):
        super().__init__()
        self.obstacle_dim = obstacle_dim
        self.goal = mlp(3, 32, 32)
        condition = 32
        if obstacle_dim:
            self.obstacle = mlp(obstacle_dim, 32, 32)
            condition += 32
        self.field = VelocityField(condition, width, action_dim)

    def encode(self, batch):
        parts = [self.goal(batch["goal"])]
        if self.obstacle_dim:
            if "obstacle" not in batch:
                raise KeyError("this model was built with obstacle_dim but the batch has no 'obstacle' field")
            parts.append(self.obstacle(batch["obstacle"]))
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
