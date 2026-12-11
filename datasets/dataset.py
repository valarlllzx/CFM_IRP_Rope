from dataclasses import dataclass

import h5py
import numpy as np
import torch


_PASSTHROUGH_KEYS = frozenset({"loss_weight"})


@dataclass
class Normalizer:
    stats: dict

    @classmethod
    def fit(cls, rows):
        stats = {}
        for key, value in rows.items():
            if key in _PASSTHROUGH_KEYS:
                continue
            mean = value.mean(0)
            std = value.std(0, unbiased=False).clamp_min(1e-5)
            stats[key] = (mean, std)
        return cls(stats)

    def encode(self, rows):
        encoded = {}
        for key, value in rows.items():
            if key in _PASSTHROUGH_KEYS:
                encoded[key] = value
                continue
            mean, std = self.stats[key]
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
