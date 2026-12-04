from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from datasets.dataset import Normalizer
from models.initial_cfm import InitialCFM
from models.mlp_baseline import Regression
from models.refinement_cfm import FEATURES, RefinementCFM


ABSOLUTE_ACTION = "absolute"
DELTA_ACTION = "delta_from_previous"


def get_model(kind, width, feedback, action_dim=12, trajectory_encoder="mlp", trajectory_channels=3, error_dim=3):
    if kind == "initial":
        return InitialCFM(width, action_dim)
    if kind == "refine":
        return RefinementCFM(width, feedback, action_dim, trajectory_encoder, trajectory_channels, error_dim)
    if kind == "mlp":
        return Regression(width, feedback, action_dim, trajectory_channels, error_dim)
    raise ValueError(f"unknown model {kind}")


@dataclass
class Policy:
    model: torch.nn.Module
    normalizer: Normalizer
    features: tuple
    kind: str
    action_representation: str | None = None

    @torch.inference_mode()
    def propose(self, observation, generator, steps, count=1):
        batch = {key: torch.as_tensor(np.asarray(observation[key]), dtype=torch.float32)
                 .unsqueeze(0).expand(count, *np.shape(observation[key])) for key in self.features}
        normalized = self.normalizer.encode(batch)
        sample = self.model.sample(normalized, generator, steps)
        return self.normalizer.decode_action(sample).numpy()


def load_policy(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    kind, width, feedback = (checkpoint[key] for key in ("kind", "width", "feedback"))
    model = get_model(kind, width, feedback, checkpoint.get("action_dim", 12),
                      checkpoint.get("trajectory_encoder", "mlp"),
                      checkpoint.get("trajectory_channels", 3), checkpoint.get("error_dim", 3))
    model.load_state_dict(checkpoint["weights"])
    return Policy(model.eval(), Normalizer(checkpoint["normalizer"]), FEATURES[feedback], kind,
                  checkpoint.get("action_representation"))
