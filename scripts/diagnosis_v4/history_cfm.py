"""Fit an aligned history-conditioned velocity field with Fourier time and AdaLN."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from envs.trajectory import ActionSpace
from models.flow_matching import mlp
from scripts.diagnosis_v3.common import LIMITS, feasible_indices, read, stable_seed, write
from scripts.diagnosis_v4.history_data import LENGTH, MAX_HISTORY, OUT, rope, throw
from scripts.diagnosis_v4.history_eval import make_scorer
from scripts.diagnosis_v4.history_models import HistoryEncoder


ARMS = ("last", "history")
EPOCHS = (16, 32, 48)
WIDTH = 64
ACTION_SPACE = ActionSpace(5)
CENTER = ((ACTION_SPACE.minimum + ACTION_SPACE.maximum) / 2).astype(np.float32)
HALF_SPAN = ((ACTION_SPACE.maximum - ACTION_SPACE.minimum) / 2).astype(np.float32)


class AdaLNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.hidden = mlp(WIDTH, 96, WIDTH)
        self.modulation = nn.Linear(96, WIDTH * 3)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        scale, shift, gate = self.modulation(condition).chunk(3, dim=-1)
        return x + gate * self.hidden(self.norm(x) * (1 + scale) + shift)


class HistoryCFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = HistoryEncoder(192, 25)
        self.register_buffer("frequencies", torch.pi * 2 ** torch.arange(8, dtype=torch.float32))
        self.time = mlp(16, 32, 32)
        self.condition = mlp(64 + 18 + 3 + 1 + 32, 96, 96)
        self.state = nn.Linear(18, WIDTH)
        self.blocks = nn.ModuleList(AdaLNBlock() for _ in range(3))
        self.output = nn.Linear(WIDTH, 18)

    def context(self, features, mode, trim=None):
        length = features["length"]
        trajectories = features["trajectory"]
        scalars = features["scalars"]
        if mode == "last":
            i = torch.arange(len(length))
            trajectories = trajectories[i, length - 1].unsqueeze(1)
            scalars = scalars[i, length - 1].unsqueeze(1)
            length = torch.ones_like(length)
        elif trim is not None:
            starts = (length - trim).clamp_min(0)
            ids = (starts[:, None] + torch.arange(trajectories.shape[1])[None, :]).clamp_max(MAX_HISTORY - 1)
            i = torch.arange(len(length))[:, None]
            trajectories, scalars = trajectories[i, ids], scalars[i, ids]
            length = length - starts
        encoded = self.history(trajectories, scalars, length)
        return torch.cat((encoded, features["anchor"], features["goal"], 2 * features["quality"] - 1), dim=-1)

    def velocity(self, state, time, encoded):
        angle = time * self.frequencies
        t = self.time(torch.cat((angle.sin(), angle.cos()), dim=-1))
        c = self.condition(torch.cat((encoded, t), dim=-1))
        h = self.state(state)
        for layer in self.blocks:
            h = layer(h, c)
        return self.output(h)

    def loss(self, batch, mode, rng, *, weighted):
        target = batch["target"]
        noise = torch.randn(target.shape, generator=rng)
        time = torch.rand((len(target), 1), generator=rng)
        trim = None
        if weighted and mode == "history":
            partial = torch.randint(1, MAX_HISTORY + 1, (len(target),), generator=rng)
            trim = torch.where(torch.rand(len(target), generator=rng) < .25, partial, MAX_HISTORY)
        prediction = self.velocity(torch.lerp(noise, target, time), time, self.context(batch, mode, trim))
        squared = (prediction - (target - noise)).square().mean(dim=-1)
        if weighted:
            weight = 1 + 2 * batch["hit"] + batch["quality"][:, 0]
            squared = squared * (weight / weight.mean())
        return squared.mean()


def state_features(goal, history):
    goal = np.asarray(goal, dtype=np.float32)
    trajectory = np.zeros((MAX_HISTORY, 192), dtype=np.float32)
    scalars = np.zeros((MAX_HISTORY, 25), dtype=np.float32)
    history = history[-MAX_HISTORY:]
    for i, trial in enumerate(history):
        trajectory[i] = ((np.asarray(trial["tip64"], dtype=np.float32) - goal) / LENGTH).ravel()
        action = (np.asarray(trial["action"], dtype=np.float32) - CENTER) / HALF_SPAN
        error = np.asarray(trial["error_vector"], dtype=np.float32) / LENGTH
        velocity = np.asarray(trial["velocity"], dtype=np.float32) / 2.
        scalars[i] = np.r_[action, error, trial["phase"], velocity]
    return {"trajectory": trajectory, "scalars": scalars, "length": len(history),
            "anchor": scalars[len(history)-1, :18].copy(), "goal": goal / LENGTH}


def positives(row):
    previous = row["history"][-1]
    eligible = [r for r in row["candidates"] if r["valid"] and (r["success"] or previous["cost"] - r["cost"] >= .001)]
    selected = []
    for r in sorted(eligible, key=lambda trial: trial["cost"]):
        action = np.asarray(r["action"])
        if all(np.linalg.norm((action - earlier["action"]) / LIMITS) >= .18 for earlier in selected):
            selected.append(r)
        if len(selected) == 16:
            break
    return selected


def pack(out):
    path = out / "cfm_fit_data.pt"
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    rows = read(out / "teacher_data.json.gz")
    records = {"train": [], "val": []}
    coverage = {}
    for row in rows:
        previous = row["history"][-1]
        labels = positives(row)
        if labels:
            coverage.setdefault(row["split"], set()).add(row["id"])
        common = state_features(row["goal"], row["history"])
        for label in labels:
            records[row["split"]].append({**common, "cost": previous["cost"],
                                          "quality": [(previous["cost"] - label["cost"]) / max(previous["cost"], 1e-6)],
                                          "target": (np.asarray(label["action"]) - previous["action"]) / LIMITS,
                                          "hit": float(label["success"])})
    packed = {}
    for split, cases in records.items():
        packed[split] = {key: torch.from_numpy(np.asarray([row[key] for row in cases],
                                                         dtype=np.int64 if key == "length" else np.float32))
                         for key in cases[0]}
    train = packed["train"]
    cost, quality = train["cost"].numpy(), train["quality"][:, 0].numpy()
    edges = np.quantile(cost, [1/3, 2/3])
    bins = np.searchsorted(edges, cost)
    requested = [np.quantile(quality[bins == i], [.70, .90]).tolist() for i in range(3)]
    write(out / "cfm_label_summary.json", {"cost_edges": edges.tolist(), "requested": requested,
                                          "splits": {key: {"rows": len(data["length"]), "hits": int(data["hit"].sum()),
                                                           "contexts": len(coverage[key])}
                                                     for key, data in packed.items()}})
    torch.save(packed, path)
    return packed


def train(out, arm, data):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    rng = torch.Generator().manual_seed(531)
    log = out / f"cfm_{arm}_fit.json"
    if log.exists() and all((out / f"cfm_{arm}_{epoch:02}.pt").exists() for epoch in EPOCHS):
        return
    train_rows, val = data["train"], data["val"]
    net = HistoryCFM()
    optim = torch.optim.AdamW(net.parameters(), lr=.0007, weight_decay=.002)
    history = []
    for epoch in range(1, EPOCHS[-1] + 1):
        net.train()
        for i in torch.randperm(len(train_rows["target"]), generator=rng).split(128):
            batch = {key: v[i] for key, v in train_rows.items()}
            loss = net.loss(batch, arm, rng, weighted=True)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        net.eval()
        val_rng = torch.Generator().manual_seed(813)
        with torch.inference_mode():
            loss = sum(len(i) * float(net.loss({k: v[i] for k, v in val.items()}, arm, val_rng, weighted=False))
                       for i in torch.arange(len(val["target"])).split(256)) / len(val["target"])
        history.append({"epoch": epoch, "validation_flow_loss": loss})
        if epoch in EPOCHS:
            torch.save({"weights": net.state_dict(), "mode": arm, "epoch": epoch}, out / f"cfm_{arm}_{epoch:02}.pt")
    write(log, {"history": history, "parameters": sum(p.numel() for p in net.parameters())})
    print(f"CFM {arm}: {len(train_rows['target'])} train rows, checkpoints {EPOCHS}", flush=True)


CFM_CACHE = {}


@torch.inference_mode()
def cfm_moves(out, arm, goal, history, seed, count, epoch=None):
    key = (out, arm, epoch)
    if key not in CFM_CACHE:
        torch.set_num_threads(1)
        if epoch is None:
            epoch = read(out / "cfm_selection.json")["selected"][arm]
        saved = torch.load(out / f"cfm_{arm}_{epoch:02}.pt", map_location="cpu", weights_only=True)
        net = HistoryCFM().eval()
        net.load_state_dict(saved["weights"])
        CFM_CACHE[key] = net, read(out / "cfm_label_summary.json")
    net, targets = CFM_CACHE[key]
    bucket = np.searchsorted(targets["cost_edges"], history[-1]["cost"])
    first, second = targets["requested"][bucket]
    observation = {name: torch.as_tensor(value).unsqueeze(0).expand(count, *np.shape(value))
                   for name, value in state_features(goal, history).items()}
    observation["quality"] = torch.tensor([first] * ((count + 1)//2) + [second] * (count//2))[:, None]
    latent = net.context(observation, arm)
    sample = torch.randn((count, 18), generator=torch.Generator().manual_seed(seed))
    for i in range(16):
        sample = sample + net.velocity(sample, torch.full((count, 1), i / 16), latent) / 16
    return np.asarray(history[-1]["action"]) + np.clip(sample.numpy(), -1, 1) * LIMITS


def validate(job):
    out, state, mode = job
    env = rope(state["physics"])
    goal = np.asarray(state["goal"], dtype=np.float32)
    history = state["history"]
    scorer = make_scorer(out, mode, history, goal)
    seed = stable_seed(5310, state["id"])
    result = {}
    for arm in ARMS:
        for epoch in EPOCHS:
            moves = cfm_moves(out, arm, goal, history, seed, 16, epoch=epoch)
            eligible = moves[feasible_indices(env, moves)]
            chosen = eligible[int(scorer(eligible).argmin())] if len(eligible) else None
            row = throw(env, goal, chosen)
            result[(arm, epoch)] = [int(row.get("success", False)),
                                    history[-1]["cost"] - row["cost"] if row["valid"] else 0.]
    return result


def select(out, workers):
    path = out / "cfm_selection.json"
    if path.exists():
        return
    val = [r for r in read(out / "teacher_data.json.gz") if r["split"] == "val"]
    mode = read(out / "dynamics_accuracy.json")["selected"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(validate, [(out, row, mode) for row in val], chunksize=1))
    options = {}
    for arm in ARMS:
        options[arm] = {}
        for epoch in EPOCHS:
            outcomes = np.asarray([row[arm, epoch] for row in rows])
            options[arm][epoch] = {"hits": int(outcomes[:, 0].sum()), "gain_m": float(outcomes[:, 1].mean())}
    best = {arm: max(entries, key=lambda e: (entries[e]["hits"], entries[e]["gain_m"], -e))
            for arm, entries in options.items()}
    write(path, {"selected": best, "contexts": len(val), "options": options})
    print("CFM physical validation", best, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    data = pack(args.out)
    if args.arm:
        train(args.out, args.arm, data)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(subprocess.run, [sys.executable, "-m", "scripts.diagnosis_v4.history_cfm",
                                            "--out", str(args.out), "--arm", mode], check=True) for mode in ARMS]
        for job in jobs:
            job.result()
    select(args.out, args.workers)


if __name__ == "__main__":
    main()
