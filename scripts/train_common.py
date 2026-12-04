"""Shared Part 1 training loop for the global Initial CFM."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

from datasets.dataset import Normalizer, load_rows
from envs.config import config
from models.initial_cfm import InitialCFM


def parser():
    defaults = config("train")["initial_cfm"]
    cli = argparse.ArgumentParser()
    cli.add_argument("--dataset", type=Path, default=Path("data/initial/labels.h5"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=defaults["epochs"])
    cli.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    cli.add_argument("--width", type=int, default=defaults["width"])
    cli.add_argument("--threads", type=int, default=defaults["threads"])
    cli.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    cli.add_argument("--seed", type=int, default=defaults["seeds"][0])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--obstacle-dim", type=int, default=0,
                     help="reserved environment-conditioning width; 0 keeps the model goal-only")
    cli.add_argument("--save-epochs", type=int, nargs="+", default=[])
    cli.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    cli.add_argument("--weight-decay", type=float, default=1e-5)
    cli.add_argument("--warmup-epochs", type=int, default=0)
    return cli


def batches(rows, order, count):
    for batch in order.split(count):
        yield {key: value[batch] for key, value in rows.items()}


def train(args):
    if min(args.epochs, args.batch_size, args.threads, args.width) < 1:
        raise ValueError("epochs, batch size, thread count and width must be positive")
    if not 0 <= args.warmup_epochs < args.epochs or args.weight_decay < 0:
        raise ValueError("invalid warmup or weight decay")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    fit_rng = torch.Generator().manual_seed(args.seed + 1)
    fields = ("goal", "action") if not args.obstacle_dim else ("goal", "obstacle", "action")
    train_rows = load_rows(args.dataset, "train", fields, args.limit, args.seed)
    valid_rows = load_rows(args.dataset, "val", fields, 8192, args.seed)
    action_dim = train_rows["action"].shape[1]
    if valid_rows["action"].shape[1] != action_dim:
        raise ValueError("training and validation action widths differ")
    model = InitialCFM(args.width, action_dim, args.obstacle_dim)
    normalizer = Normalizer.fit(train_rows)
    training = normalizer.encode(train_rows)
    validation = normalizer.encode(valid_rows)
    optimizer = (torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam)(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    tail = args.epochs - args.warmup_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tail, eta_min=args.learning_rate / 15)
    if args.warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / args.warmup_epochs,
                                                   total_iters=args.warmup_epochs)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, scheduler],
                                                          milestones=[args.warmup_epochs])
    args.out.mkdir(parents=True, exist_ok=True)
    n_train, n_val = len(train_rows["action"]), len(valid_rows["action"])
    best, history = float("inf"), []
    start = perf_counter()
    with SummaryWriter(str(args.out / "tensorboard")) as writer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = torch.zeros(())
            for batch in batches(training, torch.randperm(n_train, generator=fit_rng), args.batch_size):
                loss = model.loss(batch, fit_rng)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch["action"])
            scheduler.step()
            model.eval()
            val_rng = torch.Generator().manual_seed(args.seed + 2)
            with torch.no_grad():
                val_loss = sum(float(model.loss(batch, val_rng)) * len(batch["action"])
                               for batch in batches(validation, torch.arange(n_val), args.batch_size)) / n_val
            train_loss = float(total) / n_train
            history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            if val_loss < best or epoch in args.save_epochs:
                bundle = {"kind": "initial", "width": args.width, "action_dim": action_dim,
                          "obstacle_dim": args.obstacle_dim, "seed": args.seed, "epoch": epoch,
                          "validation": val_loss, "weights": model.state_dict(), "normalizer": normalizer.stats}
                if epoch in args.save_epochs:
                    torch.save(bundle, args.out / f"epoch{epoch:03}.pt")
                if val_loss < best:
                    best = val_loss
                    temporary = args.out / "checkpoint.tmp"
                    torch.save(bundle, temporary)
                    temporary.replace(args.out / "checkpoint.pt")
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(f"{args.out.name}, epoch {epoch:3}: train {train_loss:.5f}, "
                      f"val {val_loss:.5f}, {perf_counter() - start:.1f}s", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({
        "settings": vars(args), "samples": {"train": n_train, "validation": n_val},
        "history": history, "seconds": perf_counter() - start}, default=str, indent=2), encoding="utf-8")
