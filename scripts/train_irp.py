"""Part 2: train the 3-D Delta Dynamics on multi-scale perturbation transitions."""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from envs.config import config
from models.delta_dynamics import ACTION_SCALE, OUTPUT_SCALE, DeltaDynamics, split_trajectory


FIELDS = ("anchor", "tip", "delta", "target")
# ``world_labels_v3.h5`` predates this pipeline: it has no per-physics groups,
# calls the anchor ``previous``, and stores ``target`` as the trajectory
# *change* (already divided by the local limits) rather than the next absolute
# position. Recognized explicitly instead of being silently misread.
V3_FIELDS = ("previous", "tip", "delta", "target")


def load(path):
    """Read either the current layout or the legacy v3 world-labels layout."""
    with h5py.File(path) as file:
        fold = file["train"]
        groups = [group for group in fold.values() if isinstance(group, h5py.Group)]
        legacy = "anchor" not in (groups[0] if groups else fold) and "previous" in (
            groups[0] if groups else fold)
        if not groups:
            # Legacy layout stores datasets directly under train/ and val/.
            groups = [fold]
            legacy = True
        names = V3_FIELDS if legacy else FIELDS
        rows = {}
        for split in ("train", "val"):
            source = file[split]
            members = [group for group in source.values() if isinstance(group, h5py.Group)] or [source]
            rows[split] = {name: np.concatenate([member[field][:] for member in members], axis=0)
                           for name, field in zip(("anchor", "tip", "delta", "target"), names)}
    return rows, legacy


def encode(rows, limits, length, legacy=False):
    anchor = torch.from_numpy(rows["anchor"].astype(np.float32))
    tip = torch.from_numpy(rows["tip"].astype(np.float32))
    delta = torch.from_numpy(rows["delta"].astype(np.float32))
    if not legacy:
        # Current layout: ``target`` is the next absolute trajectory.
        delta = delta / torch.from_numpy(np.asarray(limits, dtype=np.float32))
        target = torch.from_numpy((rows["target"].astype(np.float32) - rows["tip"].astype(np.float32)) / OUTPUT_SCALE)
    else:
        # Legacy layout: ``delta`` and ``target`` are already normalized to the
        # local limits, and ``target`` is already the change.
        target = torch.from_numpy(rows["target"].astype(np.float32) / OUTPUT_SCALE)
    return {"previous": anchor / ACTION_SCALE, "tip": tip, "delta": delta, "target": target}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/irp/transitions.h5"))
    parser.add_argument("--out", type=Path, default=Path("runs/irp_3d"))
    parser.add_argument("--epochs", type=int, default=config("train")["irp"]["epochs"])
    parser.add_argument("--batch-size", type=int, default=config("train")["irp"]["batch_size"])
    parser.add_argument("--width", type=int, default=config("train")["irp"]["width"])
    parser.add_argument("--learning-rate", type=float, default=config("train")["irp"]["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=config("train")["irp"]["weight_decay"])
    parser.add_argument("--threads", type=int, default=config("train")["irp"]["threads"])
    parser.add_argument("--seed", type=int, default=config("train")["irp"]["seeds"][0])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = torch.Generator().manual_seed(args.seed + 1)
    irp = config("train")["irp"]
    length = config("env")["length"]
    rows, legacy = load(args.dataset)
    action_dim = rows["train"]["anchor"].shape[1]
    limits = np.r_[[irp["local_angle_limit_rad"]] * (action_dim - 3),
                   [irp["local_duration_limit_s"]] * 3].astype(np.float32)
    train = encode(rows["train"], limits, length, legacy)
    valid = encode(rows["val"], limits, length, legacy)
    model = DeltaDynamics(action_dim, args.width, length)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.learning_rate / 15)
    args.out.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    start = time.perf_counter()
    with SummaryWriter(str(args.out / "tensorboard")) as writer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = torch.zeros(())
            order = torch.randperm(len(train["delta"]), generator=rng)
            for batch in order.split(args.batch_size):
                prediction = model(train["previous"][batch], train["tip"][batch], train["delta"][batch])
                loss = (prediction - train["target"][batch]).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(batch)
            scheduler.step()
            model.eval()
            with torch.inference_mode():
                prediction = model(valid["previous"], valid["tip"], valid["delta"])
                val_loss = float((prediction - valid["target"]).square().mean())
                rmse = float(((prediction - valid["target"]) * OUTPUT_SCALE).square().mean().sqrt())
                baseline = float(valid["target"].square().mean().sqrt()) * OUTPUT_SCALE
            train_loss = float(total) / len(train["delta"])
            history.append({"epoch": epoch, "train": train_loss, "validation": val_loss,
                            "coordinate_rmse_m": rmse, "zero_delta_rmse_m": baseline})
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            writer.add_scalar("rmse/validation_m", rmse, epoch)
            if val_loss < best:
                best = val_loss
                bundle = {"weights": model.state_dict(), "action_dim": action_dim, "width": args.width,
                          "length": length, "epoch": epoch, "validation": val_loss, "seed": args.seed}
                temporary = args.out / "checkpoint.tmp"
                torch.save(bundle, temporary)
                temporary.replace(args.out / "checkpoint.pt")
            if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
                print(f"irp epoch {epoch:3}: train {train_loss:.5f}, val {val_loss:.5f}, "
                      f"rmse {100*rmse:.2f} cm (baseline {100*baseline:.2f} cm)", flush=True)
    (args.out / "metrics.json").write_text(json.dumps({
        "settings": vars(args) | {"action_dim": action_dim, "limits": limits.tolist(), "length": length},
        "samples": {"train": len(train["delta"]), "validation": len(valid["delta"])},
        "history": history, "seconds": time.perf_counter() - start}, default=str, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
