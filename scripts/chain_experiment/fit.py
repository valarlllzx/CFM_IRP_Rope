"""Fit both residual policies with the same architecture and training budget."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from scripts.chain_experiment.task import OUT, SETTINGS, VARIANTS


def run(job):
    task, method, seed, args = job
    folder = args.out / task / f"seed{seed}" / method
    if (folder / "metrics.json").is_file() and (folder / "checkpoint.pt").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_refine",
               "--dataset", str(args.out / f"{task}_{method}.h5"),
               "--out", str(folder), "--epochs", "120", "--batch-size", "64",
               "--threads", "1", "--seed", str(seed)]
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"{task} {method} seed {seed} trained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=VARIANTS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        plan = [(args.task, method, seed, args) for seed in SETTINGS["refinement_seeds"] for method in ("paired", "chain")]
        list(pool.map(run, plan))


if __name__ == "__main__":
    main()
