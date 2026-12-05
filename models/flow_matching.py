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


class TimeEmbedding(nn.Module):
    """Fourier features of the flow time.

    The legacy scalar embedding ``mlp(1, 32, 32)`` made the t -> 1 endpoint
    under-resolved; the swing is sensitive enough that a 0.01 rad endpoint
    jitter loses hits. Sinusoids give the field a well-conditioned time axis.
    """

    def __init__(self, width=32, frequencies=8):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * 2 ** torch.arange(frequencies, dtype=torch.float32))
        self.network = mlp(2 * frequencies, width, width)

    def forward(self, time):
        angle = time * self.frequencies
        return self.network(torch.cat((angle.sin(), angle.cos()), dim=-1))


class AdaLNBlock(nn.Module):
    """Residual block whose normalization is modulated by the condition.

    Zero-initialized modulation gates make every block start as an identity,
    which keeps the shared velocity field's initial behaviour stable.
    """

    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.hidden = mlp(width, 2 * width, width)
        self.modulation = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        scale, shift, gate = self.modulation(condition).chunk(3, dim=-1)
        return x + gate * self.hidden(self.norm(x) * (1 + scale) + shift)


class VelocityField(nn.Module):
    def __init__(self, condition_dim, width, action_dim=12, blocks=3):
        super().__init__()
        self.action_dim = action_dim
        self.time = TimeEmbedding(32)
        self.condition = mlp(condition_dim + 32, width, width)
        self.state = nn.Linear(action_dim, width)
        self.residual = nn.ModuleList(AdaLNBlock(width) for _ in range(blocks))
        self.output = nn.Linear(width, action_dim)

    def forward(self, action, time, condition):
        embedding = self.time(time)
        context = self.condition(torch.cat((condition, embedding), dim=-1))
        hidden = self.state(action)
        for block in self.residual:
            hidden = block(hidden, context)
        return self.output(hidden)


class ConditionalFlow(nn.Module):
    def loss(self, batch, generator):
        target = batch["action"]
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        if self.time_logit_mean is None:
            time = torch.rand((len(target), 1), device=target.device, generator=generator)
        else:
            logits = torch.randn((len(target), 1), device=target.device, generator=generator)
            time = (logits + self.time_logit_mean).sigmoid()
        condition = self.encode(batch)
        if self.training and self.condition_dropout:
            keep = torch.rand((len(target), 1), device=target.device, generator=generator) >= self.condition_dropout
            condition = condition * keep
        velocity = self.field(torch.lerp(noise, target, time), time, condition)
        if "loss_weight" in batch:
            error = mse_loss(velocity, target - noise, reduction="none").mean(dim=1)
            return (error * batch["loss_weight"]).mean()
        return mse_loss(velocity, target - noise)

    @torch.inference_mode()
    def sample(self, batch, generator, steps):
        if steps < 1:
            raise ValueError("integration requires at least one step")
        condition = self.encode(batch)
        temperature = getattr(self, "temperature", 1.0)
        action = torch.randn((len(condition), self.field.action_dim),
                             device=condition.device, generator=generator) * temperature

        def velocity(state, time):
            conditioned = self.field(state, time, condition)
            if self.guidance == 1:
                return conditioned
            unconditioned = self.field(state, time, torch.zeros_like(condition))
            return unconditioned + self.guidance * (conditioned - unconditioned)

        for i in range(steps):
            time = torch.full_like(action[:, :1], i / steps)
            start = velocity(action, time)
            if self.solver == "heun":
                end = velocity(action + start / steps, time + 1 / steps)
                start = 0.5 * (start + end)
            action = action + start / steps
        return action
