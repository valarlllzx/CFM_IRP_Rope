"""Fit 3- and 5-joint Initial CFM policies on matched successful goals."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from scripts.joint_experiment.common import OUT, SEEDS, TASKS


def fit(job):
    out, task, joints, seed = job
    folder = out / task / f"j{joints}" / f"seed{seed}"
    if (folder / "checkpoint.pt").is_file() and (folder / "metrics.json").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_initial", "--dataset", str(out / f"{task}_{joints}_labels.h5"),
               "--out", str(folder), "--seed", str(seed), "--epochs", "70", "--batch-size", "256",
               "--threads", "1"]
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"{task} J1–J{joints} seed {seed} trained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.out, task, joints, seed) for task in TASKS for seed in SEEDS for joints in (3, 5)]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(fit, jobs))


if __name__ == "__main__":
    main()
