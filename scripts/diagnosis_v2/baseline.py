"""Train the deterministic residual regressor on the existing expert edges."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

from scripts.diagnosis_v2.common import OUT, SEEDS, TASKS, V1


def train(job):
    task, seed = job
    directory = OUT / "phase1/mlp" / task / f"seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run([sys.executable, "-m", "scripts.train_refine", "--regression", "--dataset",
                        str(V1 / f"{task}_refinement.h5"), "--out", str(directory),
                        "--epochs", "120", "--batch-size", "64", "--seed", str(seed), "--threads", "1"],
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"Phase 1 {task} MLP seed {seed} trained", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(train, [(task, seed) for task in TASKS for seed in SEEDS]))


if __name__ == "__main__":
    main()
