"""Loaded Part 1 policy."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from datasets.dataset import Normalizer
from models.initial_cfm import InitialCFM

_FLOW_KEYS = ("blocks", "goal_bands", "solver", "time_logit_mean",
              "condition_dropout", "guidance", "temperature")


@dataclass
class Policy:
    """Sampling wrapper for a global Initial CFM."""

    model: torch.nn.Module
    normalizer: Normalizer
    kind: str = "initial"

    @torch.inference_mode()
    def propose(self, observation, generator, steps, count=1):
        keys = [key for key in ("goal",) if key in observation]
        batch = {key: torch.as_tensor(np.asarray(observation[key]), dtype=torch.float32)
                 .unsqueeze(0).expand(count, *np.shape(observation[key])) for key in keys}
        sample = self.model.sample(self.normalizer.encode(batch), generator, steps)
        return self.normalizer.decode_action(sample).numpy()


def load_policy(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    stored = checkpoint.get("flow", {})
    options = {key: stored[key] for key in _FLOW_KEYS if key in stored}
    model = InitialCFM(checkpoint["width"], checkpoint.get("action_dim", 21), **options)
    model.load_state_dict(checkpoint["weights"])
    return Policy(model.eval(), Normalizer(checkpoint["normalizer"]), "initial")
