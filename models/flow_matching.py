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
    """Sinusoidal Fourier features of flow time s in [0, 1]."""

    def __init__(self, width=32, frequencies=8):
        super().__init__()
        self.register_buffer("frequencies", torch.pi * 2 ** torch.arange(frequencies, dtype=torch.float32))
        self.network = mlp(2 * frequencies, width, width)

    def forward(self, time):
        angle = time * self.frequencies
        return self.network(torch.cat((angle.sin(), angle.cos()), dim=-1))


class AdaLNBlock(nn.Module):
    """Residual block modulated by conditioning via adaLN-Zero."""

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
    """Paper Fig. 2(a): Input -> SiLU -> conditioning u -> adaLN x 6 -> LN -> zero-init output."""

    def __init__(self, condition_dim, width, action_dim=21, blocks=6, *,
                 time_freqs=8, final_norm=True, zero_init_output=True):
        super().__init__()
        self.action_dim = action_dim
        self.register_buffer("time_frequencies",
                             torch.pi * 2 ** torch.arange(time_freqs, dtype=torch.float32))
        self.condition = mlp(condition_dim + 2 * time_freqs, width, width)
        self.state = nn.Linear(action_dim, width)
        self.residual = nn.ModuleList(AdaLNBlock(width) for _ in range(blocks))
        self.final_norm = nn.LayerNorm(width) if final_norm else nn.Identity()
        self.output = nn.Linear(width, action_dim)
        if zero_init_output:
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def forward(self, action, time, condition):
        angle = time * self.time_frequencies
        time_emb = torch.cat((angle.sin(), angle.cos()), dim=-1)
        context = self.condition(torch.cat((condition, time_emb), dim=-1))
        hidden = self.state(action)
        for block in self.residual:
            hidden = block(hidden, context)
        return self.output(self.final_norm(hidden))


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
