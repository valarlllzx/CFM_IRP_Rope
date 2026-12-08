"""Train the obstacle-conditioned global CFM (DeepSets over K=4 AABB slots).

Reads ``train.yaml:obstacle_cfm`` for defaults and forwards everything else to
``scripts.train_common``, which already knows how to build a ``set``-mode
``InitialCFM`` and how to fit the mask-aware obstacle normaliser.

    python -m scripts.train_obstacle_cfm --seed 17
    python -m scripts.train_obstacle_cfm --dataset <path> --out <dir> --epochs 5  # smoke
"""

import argparse
from pathlib import Path

from envs.config import DATA_DIR, RUNS_DIR, config


def main():
    defaults = config("train")["obstacle_cfm"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path,
                        default=Path(defaults.get("dataset", DATA_DIR / "initial/obstacles_dense.h5")))
    parser.add_argument("--out", type=Path, default=Path(defaults.get("out", RUNS_DIR / "obstacle_cfm")))
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    parser.add_argument("--width", type=int, default=defaults["width"])
    parser.add_argument("--blocks", type=int, default=defaults["blocks"])
    parser.add_argument("--ema-decay", type=float, default=defaults["ema_decay"])
    parser.add_argument("--threads", type=int, default=defaults["threads"])
    parser.add_argument("--seed", type=int, default=defaults["seeds"][0])
    parser.add_argument("--obstacle-slots", type=int, default=defaults["obstacle_slots"])
    parser.add_argument("--obstacle-embed-dim", type=int, default=defaults["obstacle_embed_dim"])
    parser.add_argument("--obstacle-dropout", type=float, default=defaults.get("obstacle_dropout", 0.15),
                        help="fraction of samples whose obstacle slots are zeroed during training")
    parser.add_argument("--obstacle-field", choices=("obstacle", "obstacle_rgbd"),
                        default=defaults.get("obstacle_field", "obstacle"),
                        help="condition on oracle boxes or on the camera-perceived slots")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-epochs", type=int, nargs="+", default=[])
    parser.add_argument("--warmup-epochs", type=int, default=2)
    args = parser.parse_args()

    from scripts.train_common import train
    train(argparse.Namespace(
        dataset=args.dataset, out=args.out, epochs=args.epochs, batch_size=args.batch_size,
        width=args.width, blocks=args.blocks, goal_bands=0, solver="euler",
        time_logit_mean=None, condition_dropout=0.0, guidance=1.0, temperature=1.0,
        ema_decay=args.ema_decay, threads=args.threads, learning_rate=args.learning_rate,
        seed=args.seed, limit=args.limit, obstacle_dim=defaults["obstacle_dim"],
        obstacle_mode="set", obstacle_slots=args.obstacle_slots,
        obstacle_embed_dim=args.obstacle_embed_dim, save_epochs=args.save_epochs,
        obstacle_dropout=args.obstacle_dropout, obstacle_field=args.obstacle_field,
        optimizer="adamw", weight_decay=1e-5, warmup_epochs=args.warmup_epochs,
    ))


if __name__ == "__main__":
    main()
