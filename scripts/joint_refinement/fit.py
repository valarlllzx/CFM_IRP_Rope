"""Fit the five-joint feedback CFM on actual adjacent rollout pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from scripts.joint_experiment.common import SEEDS, TASKS
from scripts.joint_refinement.common import OUT


def fit(job):
    task, seed, out, dataset_dir, encoder = job
    run = out / task / f"seed{seed}"
    if (run / "checkpoint.pt").is_file() and (run / "metrics.json").is_file():
        return
    run.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset", str(dataset_dir / f"{task}_refinement.h5"),
               "--out", str(run), "--epochs", "120", "--batch-size", "64", "--seed", str(seed), "--threads", "1",
               "--trajectory-encoder", encoder]
    with (run / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"{task}: 18-D refinement seed {seed} trained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--trajectory-encoder", choices=("mlp", "temporal"), default="mlp")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [(task, seed, args.out, args.dataset_dir or args.out, args.trajectory_encoder)
                for task in TASKS for seed in SEEDS]
        list(pool.map(fit, jobs))


if __name__ == "__main__":
    main()
