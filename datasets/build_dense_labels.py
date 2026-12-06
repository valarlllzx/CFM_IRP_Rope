"""Part 1 dense labels via Algorithm 1 TRACE (or legacy archive replay)."""

import argparse
from pathlib import Path

from envs.config import DATA_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=DATA_DIR / "initial/dense_trace.h5")
    parser.add_argument("--targets", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--val-goals", type=int)
    parser.add_argument("--test-goals", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    from datasets.trace_generate import generate_trace_dataset
    generate_trace_dataset(
        args.out, workers=args.workers, num_targets=args.targets, passes=args.passes,
        val_goals_count=args.val_goals, test_goals_count=args.test_goals, seed=args.seed,
    )


if __name__ == "__main__":
    main()
