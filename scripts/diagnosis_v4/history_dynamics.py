"""Fit a causal history-conditioned residual on top of the frozen v3 dynamics."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from datasets.dataset import Normalizer
from models.flow_matching import mlp
from scripts.diagnosis_v3.common import LIMITS, read, write
from scripts.diagnosis_v3.dynamics import DeltaDynamics
from scripts.diagnosis_v4.history_data import LENGTH, MAX_HISTORY, OUT, TEST_PHYSICS, V3_DDN
from scripts.diagnosis_v4.history_models import HistoryEncoder


MODES = ("last", "history")
RESIDUAL_SCALE = .1
SEED = 17
TIP_Z_LIMIT = 6.


class FrozenDynamics:
    def __init__(self):
        saved = torch.load(V3_DDN, map_location="cpu", weights_only=True)
        self.net = DeltaDynamics().eval()
        self.net.load_state_dict(saved["weights"])
        self.norm = Normalizer(saved["normalizer"])

    def predict_delta(self, previous, tip, delta, *, clip_tips=True):
        state = self.norm.encode({"previous": previous, "tip": tip, "delta": delta})
        if clip_tips:
            state["tip"] = state["tip"].clamp(-TIP_Z_LIMIT, TIP_Z_LIMIT)
        mean, std = self.norm.stats["target"]
        return self.net(state) * std + mean


class AdaptiveDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = HistoryEncoder(64 * 9, 36)
        self.residual = mlp(64 + 18 + 18, 128, 128, 64 * 3)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def encode(self, records, last_only):
        lengths = records["length"]
        traces, scalars = records["traces"], records["scalars"]
        if last_only:
            idx = torch.arange(len(lengths))
            traces = traces[idx, lengths - 1].unsqueeze(1).clone()
            scalars = scalars[idx, lengths - 1].unsqueeze(1).clone()
            traces[:, :, 192:] = 0
            scalars[:, :, 18:] = 0
            lengths = torch.ones_like(lengths)
        return self.encoder(traces, scalars, lengths)

    def forecast(self, context, previous, delta, base):
        x = torch.cat((context, previous, delta), dim=-1)
        return base + self.residual(x).reshape(-1, 64, 3) * RESIDUAL_SCALE

    def forward(self, batch, last_only):
        context = self.encode(batch, last_only)
        return self.forecast(context, batch["previous_norm"], batch["delta"], batch["base"])


def zeros(prefix, shape):
    return np.zeros((prefix, *shape), dtype=np.float32)


def pad_history(history):
    history = history[-MAX_HISTORY:]
    action = zeros(MAX_HISTORY, (18,))
    tip = zeros(MAX_HISTORY, (64, 3))
    for index, row in enumerate(history):
        action[index] = row["action"]
        tip[index] = row["tip64"]
    return action, tip, len(history)


def token_inputs(base, actions, tips, lengths):
    old_actions, old_tips = actions[:, :-1], tips[:, :-1]
    changes = (actions[:, 1:] - old_actions) / torch.as_tensor(LIMITS, dtype=torch.float32)
    valid = torch.arange(1, actions.shape[1])[None, :] < lengths[:, None]
    changes = changes * valid.unsqueeze(-1)
    observed = (tips[:, 1:] - old_tips) * valid[..., None, None]
    n, n_edges = valid.shape
    bias = torch.zeros_like(observed)
    if valid.any():
        prediction = base.predict_delta(old_actions[valid], old_tips[valid], changes[valid])
        bias[valid] = observed[valid] - prediction
    leading = tips.new_zeros((n, 1, 64, 3))
    normalized = base.norm.encode({"previous": actions})["previous"]
    traces = torch.cat((tips / LENGTH, torch.cat((leading, observed), dim=1) / RESIDUAL_SCALE,
                        torch.cat((leading, bias), dim=1) / RESIDUAL_SCALE), dim=-1)
    scalars = torch.cat((normalized, torch.cat((changes.new_zeros((n, 1, 18)), changes), dim=1)), dim=-1)
    # Keep the absolute trace contiguous in its own 192-coordinate block.
    traces = traces.reshape(n, n_edges + 1, 64, 3, 3).transpose(-3, -2).reshape(n, n_edges + 1, 576)
    return {"traces": traces, "scalars": scalars, "length": lengths}


def examples(sequences):
    for route in sequences:
        history = []
        for bundle in route["rounds"]:
            anchor = bundle["anchor"]
            if not anchor["valid"] or anchor["success"]:
                break
            history.append(anchor)
            actions, tips, length = pad_history(history)
            for trial in bundle["candidates"]:
                if trial["valid"]:
                    yield (route["split"], route["physics"], route["id"], length,
                           actions, tips, (np.asarray(trial["action"]) - anchor["action"]) / LIMITS,
                           trial["tip64"])


def pack(out):
    path = out / "dynamics_fit_data.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    routes = read(out / "dynamics_data.json.gz")
    splits = {}
    for row in examples(routes):
        splits.setdefault(row[0], []).append(row[1:])
    base = FrozenDynamics()
    packed = {}
    with torch.no_grad():
        for split, records in splits.items():
            physics, indices, lengths, actions, tips, deltas, targets = zip(*records, strict=True)
            length = torch.tensor(lengths)
            action = torch.from_numpy(np.asarray(actions, dtype=np.float32))
            tip = torch.from_numpy(np.asarray(tips, dtype=np.float32))
            delta = torch.from_numpy(np.asarray(deltas, dtype=np.float32))
            target = torch.from_numpy(np.asarray(targets, dtype=np.float32))
            i = torch.arange(len(length))
            before_tip = tip[i, length - 1]
            before_action = action[i, length - 1]
            batches = list(zip(before_action.split(512), before_tip.split(512), delta.split(512), strict=True))
            base_delta = torch.cat([base.predict_delta(a, t, d) for a, t, d in batches])
            features = token_inputs(base, action, tip, length)
            packed[split] = {
                **features, "previous_norm": base.norm.encode({"previous": before_action})["previous"],
                "base": base_delta, "target": target - before_tip, "delta": delta,
                "physics": list(physics), "id": list(indices),
            }
            if split != "train":
                packed[split]["base_raw"] = torch.cat(
                    [base.predict_delta(a, t, d, clip_tips=False) for a, t, d in batches])
    torch.save(packed, path)
    return packed


def numeric(data):
    return {key: value for key, value in data.items() if torch.is_tensor(value)}


def batch_at(data, indices):
    return {key: value[indices] for key, value in data.items()}


def fit(out, mode, packed):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 1)
    path = out / f"dynamics_{mode}.pt"
    log = out / f"dynamics_{mode}_fit.json"
    if path.exists() and log.exists():
        return
    network = AdaptiveDynamics()
    optimizer = torch.optim.AdamW(network.parameters(), lr=.0008, weight_decay=.002)
    train, val = (numeric(packed[split]) for split in ("train", "val"))
    best, history = np.inf, []
    for epoch in range(1, 37):
        network.train()
        for ids in torch.randperm(len(train["length"]), generator=rng).split(128):
            batch = batch_at(train, ids)
            pred = network(batch, mode == "last")
            loss = ((pred - batch["target"]) / RESIDUAL_SCALE).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            sse = sum(float((network(batch, mode == "last") - batch["target"]).square().sum())
                      for ids in torch.arange(len(val["length"])).split(256) for batch in [batch_at(val, ids)])
        rmse = (sse / val["target"].numel()) ** .5
        history.append({"epoch": epoch, "val_rmse_m": rmse})
        if rmse < best:
            best = rmse
            torch.save({"weights": network.state_dict(), "epoch": epoch, "last_only": mode == "last"}, path)
    write(log, {"history": history, "best_rmse_m": best})
    print(f"Adaptive DDN {mode}: {100*best:.2f} cm validation RMSE", flush=True)


def get_net(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    network = AdaptiveDynamics().eval()
    network.load_state_dict(saved["weights"])
    return network, saved["last_only"]


@torch.inference_mode()
def test(out, packed):
    data = packed["test"]
    rows = numeric(data)
    predicted = {"frozen": rows["base_raw"], "clipped": rows["base"]}
    for mode in MODES:
        network, last = get_net(out / f"dynamics_{mode}.pt")
        predicted[mode] = torch.cat([network(batch_at(rows, ids), last)
                                     for ids in torch.arange(len(rows["length"])).split(256)])
    methods = {}
    for physics in TEST_PHYSICS:
        member = np.asarray(data["physics"]) == physics
        depth = rows["length"].numpy()
        by_depth = {}
        for key, mask in (("all", member), ("one", member & (depth == 1)), ("multiple", member & (depth > 1))):
            by_depth[key] = {"count": int(mask.sum()),
                             **{mode: float((prediction[mask] - rows["target"][mask]).square().mean().sqrt())
                                for mode, prediction in predicted.items()}}
        methods[physics] = by_depth
    validation = {mode: read(out / f"dynamics_{mode}_fit.json")["best_rmse_m"] for mode in MODES}
    val = packed["val"]
    validation["clipped"] = float((val["base"] - val["target"]).square().mean().sqrt())
    validation["frozen"] = float((val["base_raw"] - val["target"]).square().mean().sqrt())
    write(out / "dynamics_accuracy.json", {"test": methods, "val_rmse_m": validation,
                                           "selected": min(validation, key=validation.get),
                                           "samples": {split: len(data["length"]) for split, data in packed.items()}})
    print(methods, flush=True)


class PreparedDynamics:
    """Compute one context per real history and reuse it over CEM rounds."""

    @torch.inference_mode()
    def __init__(self, base, model, last_only, history):
        self.base, self.net = base, model
        actions, tips, length = pad_history(history)
        self.previous = torch.from_numpy(actions[length - 1])
        self.tip = torch.from_numpy(tips[length - 1])
        self.anchor = np.asarray(history[-1]["action"])
        if model is not None:
            tokens = token_inputs(base, torch.from_numpy(actions[None]), torch.from_numpy(tips[None]),
                                  torch.tensor([length]))
            self.context = model.encode(tokens, last_only)
            self.norm_previous = base.norm.encode({"previous": self.previous})["previous"]

    @torch.inference_mode()
    def cost(self, moves, goal):
        n = len(moves)
        delta = torch.from_numpy(((moves - self.anchor) / LIMITS).astype(np.float32))
        restored = self.base.predict_delta(self.previous.expand(n, -1), self.tip.expand(n, -1, -1), delta)
        if self.net is not None:
            restored = self.net.forecast(self.context.expand(n, -1), self.norm_previous.expand(n, -1), delta, restored)
        trajectory = (restored + self.tip).numpy()
        return np.linalg.norm(trajectory - goal, axis=-1).min(axis=-1)


NETWORKS = {}


def prepared(out, mode, history):
    key = out, mode
    if key not in NETWORKS:
        torch.set_num_threads(1)
        model, last = (None, False) if mode == "clipped" else get_net(out / f"dynamics_{mode}.pt")
        NETWORKS[key] = FrozenDynamics(), model, last
    return PreparedDynamics(*NETWORKS[key], history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--arm", choices=MODES)
    args = parser.parse_args()
    packed = pack(args.out)
    if args.arm:
        fit(args.out, args.arm, packed)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(subprocess.run, [sys.executable, "-m", "scripts.diagnosis_v4.history_dynamics",
                                            "--out", str(args.out), "--arm", mode], check=True) for mode in MODES]
        for job in jobs:
            job.result()
    test(args.out, packed)


if __name__ == "__main__":
    main()
