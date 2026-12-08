"""Shared Part 1 training loop for the global Initial CFM."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

from datasets.dataset import Normalizer, load_rows
from envs.config import DATA_DIR, config
from models.initial_cfm import InitialCFM


def parser():
    defaults = config("train")["initial_cfm"]
    cli = argparse.ArgumentParser()
    cli.add_argument("--dataset", type=Path, default=DATA_DIR / "initial/dense_trace.h5")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=defaults["epochs"])
    cli.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    cli.add_argument("--width", type=int, default=defaults["width"])
    cli.add_argument("--blocks", type=int, default=defaults["blocks"])
    cli.add_argument("--goal-bands", type=int, default=defaults["goal_bands"])
    cli.add_argument("--solver", choices=("heun", "euler"), default=defaults["solver"])
    cli.add_argument("--time-logit-mean", type=float, default=defaults["time_logit_mean"])
    cli.add_argument("--condition-dropout", type=float, default=defaults["condition_dropout"])
    cli.add_argument("--guidance", type=float, default=defaults["guidance"])
    cli.add_argument("--temperature", type=float, default=defaults.get("temperature", 1.0))
    cli.add_argument("--ema-decay", type=float, default=defaults["ema_decay"])
    cli.add_argument("--threads", type=int, default=defaults["threads"])
    cli.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    cli.add_argument("--seed", type=int, default=defaults["seeds"][0])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--obstacle-dim", type=int, default=0,
                     help="reserved environment-conditioning width; 0 keeps the model goal-only")
    cli.add_argument("--obstacle-mode", choices=("flat", "set"), default="flat",
                     help="obstacle encoder mode: flat MLP or permutation-invariant set encoder")
    cli.add_argument("--obstacle-slots", type=int, default=0,
                     help="number of obstacle slots K in set mode (0 infers from dataset)")
    cli.add_argument("--obstacle-embed-dim", type=int, default=64,
                     help="embedding width of ObstacleSetEncoder in set mode")
    cli.add_argument("--obstacle-field", default="obstacle",
                     help="dataset column to condition on: 'obstacle' (oracle) or "
                          "'obstacle_rgbd' (camera-perceived slots)")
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
    obstacle_mode = getattr(args, "obstacle_mode", "flat")
    obstacle_slots = getattr(args, "obstacle_slots", 0)
    obstacle_embed_dim = getattr(args, "obstacle_embed_dim", 64)
    use_obstacles = bool(args.obstacle_dim or obstacle_mode == "set" or obstacle_slots > 0)
    obstacle_field = getattr(args, "obstacle_field", "obstacle")
    fields = ("goal", obstacle_field, "action") if use_obstacles else ("goal", "action")
    train_rows = load_rows(args.dataset, "train", fields, args.limit, args.seed,
                           optional_fields=("loss_weight",))
    valid_rows = load_rows(args.dataset, "val", fields, 8192, args.seed,
                           optional_fields=("loss_weight",))
    if use_obstacles and obstacle_field != "obstacle":
        # Train on a specific obstacle column (e.g. the camera-perceived slots) while
        # keeping the model's conditioning key fixed at "obstacle".
        train_rows["obstacle"] = train_rows.pop(obstacle_field)
        valid_rows["obstacle"] = valid_rows.pop(obstacle_field)
    action_dim = train_rows["action"].shape[1]
    goal_dim = train_rows["goal"].shape[1]
    if valid_rows["action"].shape[1] != action_dim or valid_rows["goal"].shape[1] != goal_dim:
        raise ValueError("training and validation action/goal widths differ")
    if use_obstacles:
        obs_train = train_rows["obstacle"]
        obs_val = valid_rows["obstacle"]
        if obstacle_mode == "set":
            if obs_train.ndim != 3 or obs_val.ndim != 3:
                raise ValueError("set obstacle mode requires 3D (N, K, D) obstacle tensors")
            obstacle_slots = obstacle_slots or int(obs_train.shape[1])
            obstacle_dim = args.obstacle_dim or int(obs_train.shape[2])
            if (obs_train.shape[1:] != (obstacle_slots, obstacle_dim)
                    or obs_val.shape[1:] != (obstacle_slots, obstacle_dim)):
                raise ValueError("training and validation obstacle slot shapes differ")
        else:
            if obs_train.ndim != 2 or obs_val.ndim != 2:
                raise ValueError("flat obstacle mode requires 2D (N, D) obstacle tensors")
            obstacle_dim = args.obstacle_dim or int(obs_train.shape[1])
            if obs_train.shape[1] != obstacle_dim or obs_val.shape[1] != obstacle_dim:
                raise ValueError("training and validation obstacle widths differ")
    else:
        obstacle_dim = 0
    if not 0 <= args.ema_decay < 1:
        raise ValueError("EMA decay must be in [0, 1)")
    flow = dict(blocks=args.blocks, goal_dim=goal_dim, goal_bands=args.goal_bands,
                solver=args.solver, time_logit_mean=args.time_logit_mean,
                condition_dropout=args.condition_dropout, guidance=args.guidance,
                temperature=args.temperature, obstacle_mode=obstacle_mode,
                obstacle_slots=obstacle_slots, obstacle_embed_dim=obstacle_embed_dim,
                obstacle_dropout=getattr(args, "obstacle_dropout", 0.0))
    model = InitialCFM(args.width, action_dim, obstacle_dim, **flow)
    averaged = deepcopy(model).eval().requires_grad_(False) if args.ema_decay else model
    goal_scale = None if goal_dim == 5 else config("train")["initial_cfm"]["goal_scale_m"]
    normalizer = Normalizer.fit(train_rows, goal_scale=goal_scale)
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
                if args.ema_decay:
                    with torch.no_grad():
                        torch._foreach_lerp_(list(averaged.parameters()), list(model.parameters()), 1 - args.ema_decay)
                total += loss.detach() * len(batch["action"])
            scheduler.step()
            model.eval()
            val_rng = torch.Generator().manual_seed(args.seed + 2)
            with torch.no_grad():
                val_loss = sum(float(averaged.loss(batch, val_rng)) * len(batch["action"])
                               for batch in batches(validation, torch.arange(n_val), args.batch_size)) / n_val
            train_loss = float(total) / n_train
            history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            if val_loss < best or epoch in args.save_epochs:
                bundle = {"kind": "initial", "width": args.width, "action_dim": action_dim,
                          "goal_dim": goal_dim, "obstacle_dim": obstacle_dim,
                          "seed": args.seed, "epoch": epoch, "validation": val_loss,
                          "weights": averaged.state_dict(), "normalizer": normalizer.stats,
                          "flow": flow, "goal_scale_m": goal_scale, "ema_decay": args.ema_decay}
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
