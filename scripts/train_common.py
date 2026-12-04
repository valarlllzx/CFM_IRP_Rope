import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.tensorboard import SummaryWriter

from datasets.dataset import Normalizer, load_rows
from envs.config import config
from models.policy import ABSOLUTE_ACTION, DELTA_ACTION, get_model
from models.refinement_cfm import FEATURES


def parser(refine):
    defaults = config("train")
    cli = argparse.ArgumentParser()
    cli.add_argument("--dataset", type=Path,
                     default=Path("data") / ("refinement" if refine else "initial") / "labels.h5")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=defaults["epochs"])
    cli.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    cli.add_argument("--width", type=int, default=defaults["width"])
    cli.add_argument("--threads", type=int, default=defaults["threads"])
    cli.add_argument("--learning-rate", type=float, default=defaults["learning_rate"])
    cli.add_argument("--seed", type=int, default=defaults["seeds"][0])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--regression", action="store_true")
    cli.add_argument("--save-epochs", type=int, nargs="+", default=[])
    cli.add_argument("--optimizer", choices=("adamw", "adam"), default="adamw")
    cli.add_argument("--weight-decay", type=float, default=1e-5)
    cli.add_argument("--init-scheme", choices=("default", "xavier"), default="default")
    cli.add_argument("--constant-lr", action="store_true")
    cli.add_argument("--warmup-epochs", type=int, default=0)
    if refine:
        cli.add_argument("--feedback", choices=FEATURES, default="full")
        cli.add_argument("--trajectory-encoder", choices=("mlp", "temporal"), default="mlp")
        cli.add_argument("--init-checkpoint", type=Path)
        cli.add_argument("--absolute-action", action="store_true",
                         help="Train on the dataset's next_action column as the full next action.")
        cli.add_argument("--quality-weighted", action="store_true",
                         help="Weight CFM examples by measured relative improvement and traced success-chain membership.")
        cli.add_argument("--physical-delta", action="store_true")
        cli.add_argument("--physical-trajectory", action="store_true")
    return cli


def batches(rows, order, count):
    for batch in order.split(count):
        yield {key: value[batch] for key, value in rows.items()}


def train(args, refine=False):
    if min(args.epochs, args.batch_size, args.threads, args.width) < 1:
        raise ValueError("epochs, batch size, thread count and width must be positive")
    if not 0 <= args.warmup_epochs < args.epochs or args.weight_decay < 0:
        raise ValueError("invalid warmup or weight decay")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    fit_rng = torch.Generator().manual_seed(args.seed + 1)
    feedback = args.feedback if refine else "goal"
    kind = "mlp" if args.regression else ("refine" if refine else "initial")
    encoder = getattr(args, "trajectory_encoder", "mlp")
    if encoder != "mlp" and kind != "refine":
        raise ValueError("the temporal encoder is available for Refinement CFM")
    absolute = getattr(args, "absolute_action", False)
    action_representation = ABSOLUTE_ACTION if not refine or absolute else DELTA_ACTION
    if absolute and args.physical_delta:
        raise ValueError("absolute action training cannot use the local delta normalizer")
    target = "next_action" if absolute else "action"
    fields = (*FEATURES[feedback], "action")
    train_rows = load_rows(args.dataset, "train", fields, args.limit, args.seed, action_field=target)
    valid_rows = load_rows(args.dataset, "val", fields, 8192, args.seed, action_field=target)
    sample_weight = None
    if getattr(args, "quality_weighted", False):
        if kind != "refine":
            raise ValueError("quality weighting requires refinement CFM")
        measured = load_rows(args.dataset, "train", ("action", "quality", "in_success_chain"), args.limit, args.seed)
        quality = measured["quality"].squeeze(1)
        preference = torch.exp((quality / .25).clamp(max=1.8))
        sample_weight = preference * (1. + .5 * measured["in_success_chain"].float())
        sample_weight /= sample_weight.mean()
    action_dim = train_rows["action"].shape[1]
    if valid_rows["action"].shape[1] != action_dim:
        raise ValueError("training and validation action widths differ")
    trajectory_channels = train_rows["trajectory"].shape[-1] if "trajectory" in train_rows else 3
    error_dim = train_rows["error"].shape[-1] if "error" in train_rows else 3
    model = get_model(kind, args.width, feedback, action_dim, encoder, trajectory_channels, error_dim)
    initial_checkpoint = getattr(args, "init_checkpoint", None)
    if initial_checkpoint is None:
        normalizer = Normalizer.fit(train_rows)
        if args.init_scheme == "xavier":
            for layer in model.modules():
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.xavier_uniform_(layer.weight)
                    torch.nn.init.zeros_(layer.bias)
    else:
        checkpoint = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        if ([checkpoint[key] for key in ("kind", "width", "feedback")] != [kind, args.width, feedback]
                or checkpoint.get("action_dim", 12) != action_dim
                or checkpoint.get("trajectory_encoder", "mlp") != encoder
                or checkpoint.get("trajectory_channels", 3) != trajectory_channels
                or checkpoint.get("error_dim", 3) != error_dim
                or checkpoint.get("action_representation", DELTA_ACTION) != action_representation):
            raise ValueError("initial checkpoint must use the same architecture, feedback, and action target")
        model.load_state_dict(checkpoint["weights"])
        normalizer = Normalizer(checkpoint["normalizer"])
    if getattr(args, "physical_delta", False):
        limits = config("chain")
        scale = torch.tensor([limits["local_angle_limit_rad"]] * (action_dim - 3)
                             + [limits["local_duration_limit_s"]] * 3)
        normalizer.stats["action"] = (torch.zeros_like(scale), scale)
    if getattr(args, "physical_trajectory", False):
        mean, scale = normalizer.stats["trajectory"]
        normalizer.stats["trajectory"] = (torch.zeros_like(mean), torch.ones_like(scale))
    training = normalizer.encode(train_rows)
    if sample_weight is not None:
        training["loss_weight"] = sample_weight
    validation = normalizer.encode(valid_rows)
    optimizer_type = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    tail_epochs = args.epochs - args.warmup_epochs
    if args.constant_lr:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=tail_epochs, eta_min=args.learning_rate / 15)
    if args.warmup_epochs:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1 / args.warmup_epochs, total_iters=args.warmup_epochs)
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, [warmup, scheduler], milestones=[args.warmup_epochs])
    args.out.mkdir(parents=True, exist_ok=True)
    n_train, n_val = len(train_rows["action"]), len(valid_rows["action"])
    best = float("inf")
    start = perf_counter()
    history = []
    with SummaryWriter(str(args.out / "tensorboard")) as writer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_total = torch.zeros(())
            for batch in batches(training, torch.randperm(n_train, generator=fit_rng), args.batch_size):
                loss = model.loss(batch, fit_rng)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_total += loss.detach() * len(batch["action"])
            scheduler.step()
            model.eval()
            val_rng = torch.Generator().manual_seed(args.seed + 2)
            with torch.no_grad():
                val_loss = sum(float(model.loss(batch, val_rng)) * len(batch["action"])
                               for batch in batches(validation, torch.arange(n_val), args.batch_size)) / n_val
            train_loss = float(train_total) / n_train
            history.append({"epoch": epoch, "train": train_loss, "validation": val_loss})
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            if val_loss < best or epoch in args.save_epochs:
                bundle = {"kind": kind, "feedback": feedback, "width": args.width, "action_dim": action_dim, "seed": args.seed,
                          "trajectory_encoder": encoder, "trajectory_channels": trajectory_channels, "error_dim": error_dim,
                          "action_representation": action_representation,
                          "epoch": epoch, "validation": val_loss, "weights": model.state_dict(),
                          "normalizer": normalizer.stats}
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
