import torch
from torch import nn
from torch.nn.functional import mse_loss


def mlp(*sizes):
    modules = []
    for i, (left, right) in enumerate(zip(sizes, sizes[1:])):
        modules.append(nn.Linear(left, right))
        if i < len(sizes) - 2:
            modules.append(nn.SiLU())
    return nn.Sequential(*modules)


class VelocityField(nn.Module):
    def __init__(self, condition_dim, width, action_dim=12):
        super().__init__()
        self.action_dim = action_dim
        self.time = mlp(1, 32, 32)
        self.output = mlp(action_dim + 32 + condition_dim, width, width, width, action_dim)

    def forward(self, action, time, condition):
        return self.output(torch.cat((action, self.time(time), condition), dim=-1))


class ConditionalFlow(nn.Module):
    def loss(self, batch, generator):
        target = batch["action"]
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        time = torch.rand((len(target), 1), device=target.device, generator=generator)
        condition = self.encode(batch)
        velocity = self.field(torch.lerp(noise, target, time), time, condition)
        if "loss_weight" in batch:
            error = mse_loss(velocity, target - noise, reduction="none").mean(dim=1)
            return (error * batch["loss_weight"]).mean()
        return mse_loss(velocity, target - noise)

    @torch.inference_mode()
    def sample(self, batch, generator, steps):
        if steps < 1:
            raise ValueError("Euler integration requires at least one step")
        condition = self.encode(batch)
        action = torch.randn((len(condition), self.field.action_dim), device=condition.device, generator=generator)
        for i in range(steps):
            time = torch.full_like(action[:, :1], i / steps)
            action = action + self.field(action, time, condition) / steps
        return action
