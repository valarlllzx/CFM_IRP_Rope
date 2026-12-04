"""Train matched critics with and without same-state pairwise ranking."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from datasets.dataset import Normalizer
from scripts.diagnosis_v2.critic import ImprovementCritic, tensor_bank
from scripts.diagnosis_v3.common import (
    LIMITS, MIXED, OUT, SEED, critic_scores, observation, read, selected, write,
)
from scripts.diagnosis_v3.phase1 import METHODS, metrics


EPOCHS = (8, 16, 24)
DEPLOYMENT = (METHODS[2], METHODS[4], METHODS[5])


def tensor_data(extra):
    chunks = []
    for path in (MIXED / "expanded_bank.h5", extra):
        if path is None:
            continue
        with h5py.File(path) as bank:
            chunks.append(tensor_bank(bank["train"], "A"))
    keys = chunks[0][0].keys()
    state_lists = {key: [chunk[0][key] for chunk in chunks] for key in keys}
    states = {key: torch.cat(items) for key, items in state_lists.items()}
    ids, offset = [], 0
    for context, indices, *_ in chunks:
        copies = 2 if offset else 1
        ids.extend([indices + offset] * copies)
        offset += len(context["goal"])
    candidate_data = [torch.cat([val for i, chunk in enumerate(chunks)
                                 for val in [chunk[column]] * (2 if i else 1)]) for column in (2, 3, 4)]
    return states, torch.cat(ids), *candidate_data


def batch_pairs(groups, rng):
    """Pairs never cross an observed history state."""
    order = rng.permutation(len(groups))
    for start in range(0, len(order), 8):
        chosen = [rng.choice(groups[context], (2, 16), replace=True) for context in order[start:start + 8]]
        yield torch.from_numpy(np.concatenate(chosen, axis=1))


def fit_critic(folder, *, ranked, extra=None):
    paths = {epoch: folder / f"epoch{epoch:03}.pt" for epoch in EPOCHS}
    if all(path.exists() for path in paths.values()) and (folder / "fit.json").exists():
        return paths
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 49)
    states, ids, deltas, gains, hits = tensor_data(extra)
    scales = Normalizer.fit(states)
    mean, std = scales.stats["trajectory"]
    scales.stats["trajectory"] = (torch.zeros_like(mean), torch.ones_like(std))
    states = scales.encode(states)
    network = ImprovementCritic(3, 3)
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0005, weight_decay=1e-5)
    by_id = [np.flatnonzero(ids.numpy() == i) for i in torch.unique(ids).tolist()]
    gain_norm = gains / .1
    history = []
    for epoch in range(1, EPOCHS[-1] + 1):
        losses = []
        for pair in batch_pairs(by_id, rng):
            batch = pair.flatten()
            output = network({key: value[ids[batch]] for key, value in states.items()}, deltas[batch])
            loss = F.smooth_l1_loss(output[:, 0], gain_norm[batch]) + .35 * F.binary_cross_entropy_with_logits(
                output[:, 1], hits[batch])
            if ranked:
                h, k = output[:, 0].reshape(2, -1)
                difference = gain_norm[pair[0]] - gain_norm[pair[1]]
                use = difference.abs() >= .01
                rank_loss = F.softplus(-(h - k) * difference.sign())
                loss = loss + .4 * (rank_loss * use).sum() / use.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if epoch in EPOCHS:
            torch.save({"weights": network.state_dict(), "normalizer": scales.stats,
                        "channels": 3, "error_dim": 3, "width": 128, "epoch": epoch}, paths[epoch])
    write(folder / "fit.json", {"ranked": ranked, "candidate_rows": len(ids), "history": history,
                               "source": str(extra) if extra is not None else "original"})
    print(f"Critic {folder.name}: {len(ids)} rows, rank loss={ranked}", flush=True)
    return paths


def assess(path, contexts, replay, methods=DEPLOYMENT):
    estimates = {method: [] for method in methods}
    for context, saved in zip(contexts, replay, strict=True):
        assert context["id"] == saved["id"]
        anchor = np.asarray(context["previous"]["action"])
        obs = observation(context["goal"], context["previous"], "A")
        lengths = [len(saved["banks"][method]) for method in methods]
        trials = [r for method in methods for r in saved["banks"][method]]
        scores, _ = critic_scores(path, obs, np.asarray([r["action"] for r in trials]) - anchor)
        offset = 0
        for method, length in zip(methods, lengths, strict=True):
            batch = [dict(row, predicted_gain_m=float(gain)) for row, gain in
                     zip(trials[offset:offset+length], scores[offset:offset+length], strict=True)]
            offset += length
            estimates[method].append(metrics(batch, context, method, -LIMITS, LIMITS))
    result = {}
    for method, rows in estimates.items():
        current = {}
        for score in ("critic_gain_m", "regret_m", "spearman"):
            values = [row[score] for row in rows if row.get(score) is not None]
            current[score] = float(np.mean(values)) if values else None
        current["hits"] = sum(row["critic_hit"] for row in rows)
        result[method] = current
    return result


def select_critic(root, folder, options):
    contexts = read(root / "phase1/contexts.json.gz")
    replay = read(root / "phase1/replay.json.gz")
    evaluated = []
    for path in options:
        measured = assess(path, contexts, replay)
        evaluated.append({"path": str(path), "metrics": measured})
    best = max(evaluated, key=lambda row: (
        row["metrics"][METHODS[2]]["hits"], row["metrics"][METHODS[2]]["critic_gain_m"]))
    write(folder / "selection.json", {"selected": best["path"], "results": evaluated})
    return best["path"]


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    folder = args.out / "phase2" / "critics"
    torch.set_num_threads(1)
    baseline = fit_critic(folder / "regression_bce", ranked=False)
    ranked = fit_critic(folder / "with_ranking", ranked=True)
    winner = select_critic(args.out, folder, (*ranked.values(), *baseline.values(), selected()[1]))
    print(f"Selected Critic: {winner}", flush=True)


if __name__ == "__main__":
    main()
