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
