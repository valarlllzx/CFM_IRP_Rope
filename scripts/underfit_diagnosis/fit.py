"""Controlled actor fits for capacity, input features, optimization and regularization."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from scripts.diagnosis_v2.common import FEATURES, read
from scripts.diagnosis_v2.features import state_arrays, transform
from scripts.underfit_diagnosis.common import OUT, SEEDS, SOURCE, actor_path


OPTIONS = {
    "base": [],
    "wide": ["--width", "256"],
    "initial_tcp": [],
    "with_tcp": [],
    "no_trajectory": ["--feedback", "error"],
    "slow_lr": ["--learning-rate", ".00015"],
    "fast_lr": ["--learning-rate", ".0015"],
    "warmup": ["--warmup-epochs", "6"],
    "adam": ["--optimizer", "adam"],
    "xavier": ["--init-scheme", "xavier"],
    "long": ["--epochs", "120"],
    "no_decay": ["--weight-decay", "0"],
}
VARIANTS = {"initial_tcp": "B", "with_tcp": "C"}
PHASES = {1: ("base", "wide"), 2: ("initial_tcp", "with_tcp", "no_trajectory"),
          3: ("slow_lr", "fast_lr", "warmup", "adam", "xavier", "long"), 5: ("no_decay",)}


def dataset(out, name):
    if name not in VARIANTS:
        return SOURCE / "expanded_labels.h5"
    path = out / f"{name}.h5"
    partial = path.with_suffix(".partial.h5")
    with h5py.File(SOURCE / "expanded_labels.h5") as baseline, h5py.File(partial, "w") as target:
        for split, bank in (("train", "expanded"), ("val", "pooled")):
            with h5py.File(SOURCE / f"{bank}_bank.h5") as source:
                fold = source[split]
                chosen = fold["candidates/positive"][:]
                ids = fold["candidates/context_id"][:][chosen]
                features = transform(state_arrays(fold["states"]), VARIANTS[name])
                actions = fold["candidates/candidate_delta"][:][chosen].astype(np.float32)
                np.testing.assert_array_equal(actions, baseline[f"{split}/mixed/action"][:])
                group = target.create_group(f"{split}/mixed")
                for key in FEATURES:
                    values = features[key][ids].astype(np.float32)
                    if key != "trajectory":
                        np.testing.assert_array_equal(values, baseline[f"{split}/mixed/{key}"][:])
                    group.create_dataset(key, data=values, compression="lzf")
                group.create_dataset("action", data=actions, compression="lzf")
    partial.replace(path)
    return path


def train(job):
    out, name, seed, labels = job
    stop = 120 if name == "long" else 72
    path = actor_path(out, name, seed, stop)
    metrics = path.parent / "metrics.json"
    if path.is_file() and metrics.is_file():
        with h5py.File(labels) as file:
            sizes = {"train": len(file["train/mixed/action"]), "validation": len(file["val/mixed/action"])}
        if read(metrics)["samples"] == sizes:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoints = ["24", "48", "72", "120"] if name == "long" else ["24", "48", "72"]
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset", str(labels), "--out", str(path.parent),
               "--seed", str(seed), "--batch-size", "128", "--threads", "1", "--epochs", "72",
               "--learning-rate", ".0005", "--constant-lr", "--physical-delta",
               "--save-epochs", *checkpoints, *OPTIONS[name]]
    if name != "no_trajectory":
        command.append("--physical-trajectory")
    with (path.parent / "train.log").open("w", encoding="utf-8") as file:
        subprocess.run(command, check=True, stdout=file, stderr=subprocess.STDOUT)
    print(f"fit {name} seed {seed}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", type=int, choices=PHASES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in PHASES[args.phase]:
        labels = dataset(args.out, name)
        seeds = (17,) if args.phase == 3 else SEEDS
        jobs.extend((args.out, name, seed, labels) for seed in seeds)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(train, jobs))


if __name__ == "__main__":
    main()
