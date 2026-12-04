"""Improvement critic fitted to all valid candidate responses."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from datasets.dataset import Normalizer
from models.flow_matching import mlp
from models.refinement_cfm import FeedbackEncoder
from scripts.diagnosis_v2.common import FEATURES, LIMITS, OUT, SEEDS, TASKS, read, write
from scripts.diagnosis_v2.features import state_arrays, transform


class ImprovementCritic(nn.Module):
    def __init__(self, channels, error_dim, width=128):
        super().__init__()
        self.encode = FeedbackEncoder("full", len(LIMITS), channels, error_dim)
        self.output = mlp(self.encode.width + len(LIMITS), width, width, width, 2)

    def forward(self, context, delta):
        return self.output(torch.cat([self.encode(context), delta], dim=1))


def tensor_bank(fold, variant):
    context = {key: torch.from_numpy(value) for key, value in
               transform(state_arrays(fold["states"]), variant).items()}
    rows = fold["candidates"]
    valid = rows["valid"][:]
    context_id = torch.as_tensor(rows["context_id"][:][valid], dtype=torch.long)
    np.testing.assert_array_equal(fold["states/context_id"][:], np.arange(len(context["goal"])))
    return (context, context_id, torch.from_numpy((rows["candidate_delta"][:][valid] / LIMITS).astype("f4")),
            torch.as_tensor(rows["improvement"][:][valid], dtype=torch.float32),
            torch.as_tensor(rows["success"][:][valid], dtype=torch.float32))


def file_for(root, task, seed):
    return root / "phase3/critics" / task / f"seed{seed}" / "checkpoint.pt"


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    critic = ImprovementCritic(saved["channels"], saved["error_dim"], saved.get("width", 128))
    critic.load_state_dict(saved["weights"])
    return critic.eval(), Normalizer(saved["normalizer"])


@torch.inference_mode()
def score(critic, scales, obs, deltas):
    context = {key: torch.as_tensor(np.asarray(obs[key]), dtype=torch.float32)
               .unsqueeze(0).expand(len(deltas), *np.shape(obs[key])) for key in FEATURES}
    delta = torch.from_numpy((deltas / LIMITS).astype("f4"))
    prediction = critic(scales.encode(context), delta)
    return prediction[:, 0].numpy() * .1, torch.sigmoid(prediction[:, 1]).numpy()


def rank_validation(prediction, context_ids, improvement, hits):
    regrets, successes, gain = [], [], []
    for context_id in np.unique(context_ids):
        indices = np.flatnonzero(context_ids == context_id)
        choice = indices[np.argmax(prediction[indices])]
        gain.append(improvement[choice])
        regrets.append(improvement[indices].max() - improvement[choice])
        successes.append(hits[choice])
    return {"contexts": len(gain), "mean_improvement_m": float(np.mean(gain)),
            "mean_oracle_regret_m": float(np.mean(regrets)), "success_rate": float(np.mean(successes))}


def train(job):
    out, task, seed, variant = job
    bank = out / "phase2" / f"{task}_bank.h5"
    stats = fit_bank(bank, bank, file_for(out, task, seed), variant, seed)
    print(f"Phase 3 Critic {task} seed {seed}: {stats}", flush=True)


def fit_bank(train_bank, val_bank, path, variant, seed, *, initial=None, rate=.001, epochs=50,
             width=128, positive_weight=1., gain_loss="smooth_l1"):
    with h5py.File(train_bank) as bank:
        training = tensor_bank(bank["train"], variant)
    with h5py.File(val_bank) as bank:
        validation = tensor_bank(bank["val"], variant)
    train_states, train_ids, train_delta, train_gain, train_hits = training
    val_states, val_ids, val_delta, val_gain, val_hits = validation
    # Use unique historical states to fit the condition transform.
    scales = Normalizer.fit(train_states)
    if variant not in ("A_z", "A_delta"):
        mean, std = scales.stats["trajectory"]
        scales.stats["trajectory"] = (torch.zeros_like(mean), torch.ones_like(std))
    channels = train_states["trajectory"].shape[-1]
    error_dim = train_states["error"].shape[-1]
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 421)
    network = ImprovementCritic(channels, error_dim, width)
    if initial is not None:
        checkpoint = torch.load(initial, map_location="cpu", weights_only=True)
        if (checkpoint["channels"], checkpoint["error_dim"], checkpoint.get("width", 128)) != (channels, error_dim, width):
            raise ValueError("Critic checkpoint and bank feature widths differ")
        network.load_state_dict(checkpoint["weights"])
        scales = Normalizer(checkpoint["normalizer"])
    train_states, val_states = scales.encode(train_states), scales.encode(val_states)
    optimizer = torch.optim.AdamW(network.parameters(), lr=rate, weight_decay=1e-5)
    best = -np.inf
    class_weight = torch.tensor(positive_weight)
    path.parent.mkdir(parents=True, exist_ok=True)
    gain_regression = {"smooth_l1": F.smooth_l1_loss, "mse": F.mse_loss}[gain_loss]
    for epoch in range(1, epochs + 1):
        network.train()
        for indices in torch.randperm(len(train_delta), generator=rng).split(256):
            context = {key: value[train_ids[indices]] for key, value in train_states.items()}
            prediction = network(context, train_delta[indices])
            loss = (gain_regression(prediction[:, 0], train_gain[indices] / .1)
                    + .35 * F.binary_cross_entropy_with_logits(
                        prediction[:, 1], train_hits[indices], pos_weight=class_weight))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            valid = network({key: value[val_ids] for key, value in val_states.items()}, val_delta)
            quality = rank_validation(valid[:, 0].numpy(), val_ids.numpy(), val_gain.numpy(), val_hits.numpy())
        if quality["mean_improvement_m"] > best:
            best = quality["mean_improvement_m"]
            stats = {"epoch": epoch, "train_candidates": len(train_delta), "validation_candidates": len(val_delta),
                     "variant": variant, "initial_checkpoint": str(initial) if initial else None, **quality}
            checkpoint = {"weights": network.state_dict(), "normalizer": scales.stats, "channels": channels,
                          "error_dim": error_dim, "width": width, "stats": stats}
            temp = path.with_suffix(".tmp")
            torch.save(checkpoint, temp)
            temp.replace(path)
            write(path.parent / "metrics.json", stats)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    variants = read(args.out / "phase3/representation_selection.json")["variants"]
    torch.set_num_threads(1)
    # Training uses torch's process-wide random generator; independent fits are sequential.
    for task in TASKS:
        for seed in SEEDS:
            train((args.out, task, seed, variants[task]))


if __name__ == "__main__":
    main()
