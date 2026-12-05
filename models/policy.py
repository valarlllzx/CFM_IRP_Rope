"""Loaded Part 1 policy and Part 2 dynamics scorer."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from datasets.dataset import Normalizer
from models.delta_dynamics import NOMINAL_LENGTH, DeltaDynamics, dynamics_cost
from models.initial_cfm import InitialCFM


@dataclass
class Policy:
    """Sampling wrapper for a global Initial CFM (Part 1)."""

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


@dataclass
class DynamicsScorer:
    """Delta dynamics with the action limits needed to normalize a candidate."""

    model: torch.nn.Module
    limits: np.ndarray
    length: float = NOMINAL_LENGTH

    @classmethod
    def load(cls, path, limits):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = DeltaDynamics(checkpoint.get("action_dim", 18), checkpoint.get("width", 256),
                              checkpoint.get("length", NOMINAL_LENGTH))
        model.load_state_dict(checkpoint["weights"])
        return cls(model.eval(), np.asarray(limits, dtype=float), checkpoint.get("length", NOMINAL_LENGTH))

    def cost(self, moves, goal, anchor_action, anchor_tip):
        return dynamics_cost(self.model, anchor_action, anchor_tip, moves, self.limits, goal)


def load_policy(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    options = checkpoint.get("flow", dict(blocks=3, goal_bands=0, solver="euler", time_logit_mean=None))
    model = InitialCFM(checkpoint["width"], checkpoint.get("action_dim", 12),
                       checkpoint.get("obstacle_dim", 0), **options)
    model.load_state_dict(checkpoint["weights"])
    return Policy(model.eval(), Normalizer(checkpoint["normalizer"]), "initial")
