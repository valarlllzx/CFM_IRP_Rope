"""Loaded Part 1 policy."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from datasets.dataset import Normalizer
from models.initial_cfm import InitialCFM


@dataclass
class Policy:
    """Sampling wrapper for a global Initial CFM."""

    model: torch.nn.Module
    normalizer: Normalizer
    kind: str = "initial"

    @torch.inference_mode()
    def propose(self, observation, generator, steps, count=1):
        keys = [key for key in ("goal", "obstacle") if key in observation]
        batch = {key: torch.as_tensor(np.asarray(observation[key]), dtype=torch.float32)
                 .unsqueeze(0).expand(count, *np.shape(observation[key])) for key in keys}
        sample = self.model.sample(self.normalizer.encode(batch), generator, steps)
        return self.normalizer.decode_action(sample).numpy()


def load_policy(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    options = dict(checkpoint.get("flow", dict(
        blocks=6, goal_dim=checkpoint.get("goal_dim", 5), goal_bands=0,
        solver="euler", time_logit_mean=None)))
    if "goal_dim" not in options:
        options["goal_dim"] = checkpoint.get("goal_dim", checkpoint["normalizer"]["goal"][0].shape[0])
    for key, default in (("obstacle_mode", "flat"), ("obstacle_slots", 0), ("obstacle_embed_dim", 64)):
        if key not in options and key in checkpoint:
            options[key] = checkpoint[key]
        else:
            options.setdefault(key, default)
    model = InitialCFM(checkpoint["width"], checkpoint.get("action_dim", 21),
                       checkpoint.get("obstacle_dim", 0), **options)
    model.load_state_dict(checkpoint["weights"])
    return Policy(model.eval(), Normalizer(checkpoint["normalizer"]), "initial")
