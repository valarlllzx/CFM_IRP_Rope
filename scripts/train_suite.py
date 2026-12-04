"""Train all primary checkpoints and the seed-17 feedback ablations on CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from envs.config import config


JOBS = (("initial", "initial", []), ("refine", "refine", []),
        ("mlp", "initial", ["--regression"]), ("mlp_refine", "refine", ["--regression"]))
ABLATIONS = (("ablate_goal", "refine", ["--feedback", "goal"]),
             ("ablate_previous", "refine", ["--feedback", "previous"]),
             ("ablate_error", "refine", ["--feedback", "error"]))


def run(job):
    seed, (name, module, extra), args = job
    folder = args.out / f"seed{seed}" / name
    if args.resume and (folder / "metrics.json").is_file() and (folder / "checkpoint.pt").is_file():
        print(f"{seed}/{name}: already completed", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", f"scripts.train_{module}", "--seed", str(seed),
               "--out", str(folder), "--threads", str(args.threads), "--epochs", str(args.epochs), *extra]
    start = perf_counter()
    print(f"{seed}/{name}: started", flush=True)
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    if status.returncode:
        raise RuntimeError(f"{seed}/{name} failed; see {folder / 'train.log'}")
    print(f"{seed}/{name}: completed in {perf_counter() - start:.1f}s", flush=True)


def main():
    defaults = config("train")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=defaults["seeds"])
    parser.add_argument("--ablation-seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = [(seed, model, args) for seed in args.seeds for model in JOBS]
    jobs.extend((seed, model, args) for seed in args.ablation_seeds if seed in args.seeds for model in ABLATIONS)
    with ThreadPoolExecutor(args.jobs) as pool:
        for _ in pool.map(run, jobs):
            pass


if __name__ == "__main__":
    main()
