import json
from pathlib import Path

import numpy as np


OUT = Path("runs/diagnosis_v1")
SEEDS = (17, 31, 75)
THRESHOLD = 0.03


def write(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".json")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read(name):
    return json.loads((OUT / (name + ".json")).read_text(encoding="utf-8"))


def quantiles(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return np.quantile(values, [0.1, 0.5, 0.9]).tolist() if len(values) else [None] * 3


def stats(errors):
    errors = np.asarray(errors, dtype=float)
    valid = np.isfinite(errors)
    return {"n": len(errors), "valid": int(valid.sum()), "successes": int(np.sum(errors <= THRESHOLD)),
            "mean_m": float(errors[valid].mean()) if valid.any() else None, "error_m": quantiles(errors)}


def paired_ci(first, second, seed=751):
    diff = np.asarray(first, dtype=float) - np.asarray(second, dtype=float)
    rng = np.random.default_rng(seed)
    effect = rng.choice(diff, size=(5000, len(diff)), replace=True).mean(axis=1)
    return {"delta": float(diff.mean()), "ci95": np.quantile(effect, [0.025, 0.975]).tolist()}
