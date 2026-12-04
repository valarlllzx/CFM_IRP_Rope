"""Assess critic capacity and the auxiliary classification loss on measured candidates."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from scripts.diagnosis_v2.common import read, write
from scripts.diagnosis_v2.critic import fit_bank, load, rank_validation, tensor_bank
from scripts.underfit_diagnosis.common import OUT, SOURCE, SPLITS


ARMS = {1: ("current", "base", "wide"), 3: ("mse",), 4: ("weighted",)}


def average_precision(scores, labels):
    order = np.argsort(-scores, kind="stable")
    y = labels[order]
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    return float(np.sum(precision * y) / np.sum(y))


@torch.inference_mode()
def audit(path, raw):
    model, scale = load(path)
    metrics = {"parameters": sum(p.numel() for p in model.parameters())}
    for split, bank in raw.items():
        states, ids, delta, gains, labels = bank
        observed = scale.encode(states)
        output = torch.cat([
            model({key: value[batch] for key, value in observed.items()}, chunk)
            for batch, chunk in zip(ids.split(1024), delta.split(1024))
        ]).numpy()
        predicted_gain = output[:, 0] * .1
        metrics[split] = {
            "mean_abs_error_m": float(np.mean(abs(predicted_gain - gains.numpy()))),
            "success_average_precision": average_precision(output[:, 1], labels.numpy()),
            "success_prevalence": float(labels.mean()),
            "success_head_top_hit_rate": rank_validation(
                output[:, 1], ids.numpy(), gains.numpy(), labels.numpy())["success_rate"],
            **rank_validation(predicted_gain, ids.numpy(), gains.numpy(), labels.numpy()),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", type=int, choices=ARMS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    path = SOURCE / "expanded_bank.h5"
    with h5py.File(path) as file:
        raw = {split: tensor_bank(file[split], "A") for split in SPLITS}
    positive = float(raw["train"][-1].mean())
    results = {}
    for name in ARMS[args.phase]:
        if name == "current":
            checkpoint = Path(read(SOURCE / "expanded/selection.json")["selected"]["17"]["critic"])
        else:
            checkpoint = args.out / "critics" / name / "checkpoint.pt"
            kwargs = {"width": 256} if name == "wide" else {}
            if name == "weighted":
                kwargs["positive_weight"] = float(np.sqrt((1 - positive) / positive))
            if name == "mse":
                kwargs["gain_loss"] = "mse"
            if not checkpoint.is_file():
                fit_bank(path, path, checkpoint, "A", 17, rate=.0005, epochs=30, **kwargs)
        results[name] = audit(checkpoint, raw)
        print(f"critic {name}: {results[name]['val']}", flush=True)
    write(args.out / f"critic_phase{args.phase}.json", results)


if __name__ == "__main__":
    main()
