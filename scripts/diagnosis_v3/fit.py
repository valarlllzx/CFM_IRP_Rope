"""Fit the matched v3 refinement models and record training-only quality ranges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import math
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from scripts.diagnosis_v3.common import OUT, SEED, read, write


BATCH = 128
UPDATES = 4176
ARMS = {
    "delta": ("positive", "full", ()),
    "absolute": ("positive", "full", ("--absolute-action",)),
    "weighted": ("positive", "full", ("--quality-weighted",)),
    "quality_positive": ("positive", "quality_full", ()),
    "quality_nonnegative": ("nonnegative", "quality_full", ()),
    "quality_all": ("all", "quality_full", ()),
}


def train_settings(directory, dataset, feedback, extra=()):
    with h5py.File(dataset) as file:
        groups = list(file["train"].values())
        n = sum(len(group["action"]) for group in groups)
        cost = np.concatenate([g["previous_cost"][:] for g in groups])
        quality = np.concatenate([g["quality"][:, 0] for g in groups])
    batches = math.ceil(n / BATCH)
    epochs = round(UPDATES / batches)
    checkpoints = sorted({max(1, round(epochs * fraction)) for fraction in (1/3, 2/3, 1)})
    bins = np.quantile(cost, [1/3, 2/3])
    categories = np.searchsorted(bins, cost)
    target = [[float(v) for v in np.quantile(quality[(categories == i) & (quality > 0)], [.65, .85])]
              for i in range(3)]
    return {"directory": str(directory), "dataset": str(dataset), "feedback": feedback, "extra": list(extra),
            "epochs": epochs, "checkpoints": checkpoints, "updates": batches * epochs, "sample_count": n,
            "quality_bins": bins.tolist(), "quality_targets": target}


def train_actor(config):
    directory = Path(config["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    extra = config["extra"]
    epochs, checkpoints = config["epochs"], config["checkpoints"]
    log = directory / "metrics.json"
    if log.exists() and all((directory / f"epoch{e:03}.pt").exists() for e in checkpoints):
        saved = read(log)
        if saved["samples"]["train"] == config["sample_count"] and saved["settings"]["epochs"] == epochs:
            return config
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset", config["dataset"], "--out", str(directory),
               "--seed", str(SEED), "--epochs", str(epochs), "--batch-size", str(BATCH), "--width", "128",
               "--threads", "1", "--learning-rate", ".0005", "--constant-lr",
               "--feedback", config["feedback"], "--save-epochs", *map(str, checkpoints), *extra]
    if "--absolute-action" not in extra:
        command.append("--physical-delta")
    if "full" in config["feedback"]:
        command.append("--physical-trajectory")
    with (directory / "train.log").open("w", encoding="utf-8") as file:
        subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=True)
    print(f"{directory.name}: {config['sample_count']} rows, {epochs} epochs, {config['updates']} updates", flush=True)
    return config


def fit_actors(folder, data_folder, arms=ARMS, workers=4):
    settings = {name: train_settings(folder / "actors" / name, data_folder / f"{mode}_labels.h5", feedback, extra)
                for name, (mode, feedback, extra) in arms.items()}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(train_actor, settings.values()))
    write(folder / "actor_training.json", settings)
    return settings


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    folder = args.out / "phase2"
    fit_actors(folder, folder, workers=args.workers)


if __name__ == "__main__":
    main()
