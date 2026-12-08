from dataclasses import dataclass

import h5py
import numpy as np
import torch


_PASSTHROUGH_KEYS = frozenset({"loss_weight"})


@dataclass
class Normalizer:
    stats: dict

    @classmethod
    def fit(cls, rows, goal_scale=None):
        stats = {}
        for key, value in rows.items():
            if key in _PASSTHROUGH_KEYS:
                continue
            if key == "obstacle" and value.ndim == 3:
                valid = value[..., 0] > 0.5
                if valid.any():
                    pooled = value[valid]
                    mean = pooled.mean(0)
                    std = pooled.std(0, unbiased=False).clamp_min(1e-5)
                else:
                    mean = torch.zeros(value.shape[-1], dtype=value.dtype, device=value.device)
                    std = torch.ones(value.shape[-1], dtype=value.dtype, device=value.device)
                mean = mean.clone()
                std = std.clone()
                # Keep valid_mask (idx 0) and allow_contact (idx 10) unscaled.
                mean[0] = 0.0
                std[0] = 1.0
                if value.shape[-1] > 10:
                    mean[10] = 0.0
                    std[10] = 1.0
                stats[key] = (mean, std)
                continue
            mean = value.mean(0)
            std = value.std(0, unbiased=False).clamp_min(1e-5)
            if key == "goal" and value.shape[-1] == 5:
                # Keep unit-circle direction (cos theta, sin theta) unscaled in [-1, 1].
                mean = mean.clone()
                std = std.clone()
                mean[3:] = 0.0
                std[3:] = 1.0
            stats[key] = (mean, std)
        if goal_scale is not None:
            if not np.isfinite(goal_scale) or goal_scale <= 0:
                raise ValueError("goal scale must be positive and finite")
            origin = torch.zeros_like(stats["goal"][0])
            scale = torch.ones_like(origin)
            scale[:3] = goal_scale
            stats["goal"] = (origin, scale)
        return cls(stats)

    def encode(self, rows):
        encoded = {}
        for key, value in rows.items():
            if key in _PASSTHROUGH_KEYS:
                encoded[key] = value
                continue
            mean, std = self.stats[key]
            if key == "obstacle" and value.ndim == 3:
                valid = value[..., :1] > 0.5
                scaled = (value - mean) / std
                encoded[key] = torch.where(valid, scaled, torch.zeros_like(scaled))
            else:
                encoded[key] = (value - mean) / std
        return encoded

    def decode_action(self, value):
        mean, stdev = self.stats["action"]
        return value * stdev + mean


def load_rows(path, split, fields, limit=None, seed=0, *, action_field="action", optional_fields=()):
    columns = {key: action_field if key == "action" else key for key in fields}
    with h5py.File(path) as file:
        groups = list(file[split].values())
        if not groups:
            raise ValueError(f"empty {split} data")
        rows = {key: np.concatenate([group[column][:] for group in groups], axis=0)
                for key, column in columns.items()}
        for key in optional_fields:
            if key in rows:
                continue
            column = action_field if key == "action" else key
            if all(column in group for group in groups):
                rows[key] = np.concatenate([group[column][:] for group in groups], axis=0)
    size = len(rows["action"])
    if not size:
        raise ValueError(f"empty {split} data")
    if limit and size > limit:
        order = np.random.default_rng(seed).choice(size, limit, replace=False)
        rows = {key: value[order] for key, value in rows.items()}
    tensors = {}
    for key, value in rows.items():
        tensor = torch.from_numpy(value)
        if key == "loss_weight":
            tensor = tensor.to(torch.float32)
            if tensor.ndim == 2 and tensor.shape[1] == 1:
                tensor = tensor.squeeze(1)
            elif tensor.ndim != 1:
                raise ValueError(f"expected 1D loss_weight, got shape {tuple(tensor.shape)}")
        tensors[key] = tensor
    return tensors
