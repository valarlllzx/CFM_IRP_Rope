from dataclasses import dataclass

import h5py
import numpy as np
import torch


@dataclass
class Normalizer:
    stats: dict

    @classmethod
    def fit(cls, rows, goal_scale=None):
        stats = {key: (value.mean(0), value.std(0, unbiased=False).clamp_min(1e-5))
                 for key, value in rows.items()}
        if goal_scale is not None:
            if not np.isfinite(goal_scale) or goal_scale <= 0:
                raise ValueError("goal scale must be positive and finite")
            origin = torch.zeros_like(stats["goal"][0])
            stats["goal"] = (origin, torch.full_like(origin, goal_scale))
        return cls(stats)

    def encode(self, rows):
        return {key: (value - self.stats[key][0]) / self.stats[key][1]
                for key, value in rows.items()}

    def decode_action(self, value):
        mean, stdev = self.stats["action"]
        return value * stdev + mean


def load_rows(path, split, fields, limit=None, seed=0, *, action_field="action"):
    columns = {key: action_field if key == "action" else key for key in fields}
    with h5py.File(path) as file:
        groups = list(file[split].values())
        rows = {key: np.concatenate([group[column][:] for group in groups], axis=0)
                for key, column in columns.items()}
    size = len(rows["action"])
    if not size:
        raise ValueError(f"empty {split} data")
    if limit and size > limit:
        order = np.random.default_rng(seed).choice(size, limit, replace=False)
        rows = {key: value[order] for key, value in rows.items()}
    return {key: torch.from_numpy(value) for key, value in rows.items()}
