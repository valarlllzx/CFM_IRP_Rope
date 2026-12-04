"""IRP-style delta dynamics in a fixed world frame."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from datasets.dataset import Normalizer
from models.flow_matching import mlp
from models.trajectory_encoder import TrajectoryEncoder
from scripts.diagnosis_v2.common import OUT as V2
from scripts.diagnosis_v3.common import LIMITS, MIXED, SEED, environment, write


class DeltaDynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = TrajectoryEncoder(3)
        self.predict = mlp(100, 256, 256, 192)

    def forward(self, batch):
        conditions = torch.cat((batch["previous"], self.encode(batch["tip"]), batch["delta"]), dim=1)
        return self.predict(conditions).reshape(-1, 64, 3)


def columns(fold):
    states, candidates = fold["states"], fold["candidates"]
    valid = candidates["valid"][:]
    return {**{name: states[name][:] for name in ("episode_id", "goal", "physics_id", "previous_action", "tip64")},
            "context": candidates["context_id"][:][valid], "actions": candidates["candidate_action"][:][valid],
            "delta": candidates["candidate_delta"][:][valid], "cost": candidates["candidate_cost"][:][valid]}


def archive_rows(path):
    """Read one JSON array item at a time from the large compressed banks."""
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as file:
        if file.read(1) != "[":
            raise ValueError(f"Expected a candidate array in {path}")
        buffer = file.read(2**20)
        while buffer:
            buffer = buffer.lstrip(", \n\r\t")
            if buffer.startswith("]"):
                return
            try:
                row, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                extra = file.read(2**20)
                if not extra:
                    raise
                buffer += extra
                continue
            yield row
            buffer = buffer[end:] or file.read(2**20)
    raise ValueError(f"Incomplete candidate array in {path}")


def recover_archived(data, future):
    lookup, candidate_rows = {}, {}
    for split, bank in data.items():
        lookup[split] = {(int(eid), tuple(action)): i for i, (eid, action) in
                         enumerate(zip(bank["episode_id"], bank["previous_action"], strict=True))}
        unique, start = np.unique(bank["context"], return_index=True)
        end = np.r_[start[1:], len(bank["context"])]
        candidate_rows[split] = dict(zip(unique, zip(start, end, strict=True), strict=True))
    for offset, source in enumerate(("ordinary", "far")):
        for state in archive_rows(V2 / f"phase2/{source}_bank.json.gz"):
            split = state["split"]
            key = (offset * 10000 + state["episode_id"], tuple(state["previous"]["action"]))
            ident = lookup[split].get(key)
            if ident not in candidate_rows[split]:
                continue
            valid = [r for r in state["candidates"] if r["valid"]]
            left, right = candidate_rows[split][ident]
            if len(valid) != right - left:
                continue
            same_actions = np.allclose([r["action"] for r in valid], data[split]["actions"][left:right], atol=1e-10, rtol=0)
            same_cost = np.allclose([r["geometric_error_m"] for r in valid], data[split]["cost"][left:right], atol=1e-8, rtol=0)
            if not (same_actions and same_cost):
                continue
            for index, trial in enumerate(valid, start=left):
                if "tip64" in trial:
                    future[split][index] = trial["tip64"]


def replay_world(job):
    split, cid, physics, goal, indices, actions, costs = job
    env = environment(physics)
    tips = []
    for action, cost in zip(actions, costs, strict=True):
        env.reset(goal)
        row = env.execute(action, record_full=False)
        if not row["valid"]:
            raise ValueError(f"Recorded candidate {split}/{cid} did not replay")
        geometric = np.linalg.norm(goal - row["tip_trajectory"], axis=-1).min()
        np.testing.assert_allclose(geometric, cost, atol=1e-8, rtol=0)
        tips.append(row["tip64"])
    return split, cid, indices, np.asarray(tips, dtype=np.float32)


def build_world_labels(folder, workers):
    path = folder / "world_labels.h5"
    if path.exists() and (folder / "world_data.json").exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    with (h5py.File(MIXED / "expanded_bank.h5") as train, h5py.File(MIXED / "pooled_bank.h5") as val):
        data = {"train": columns(train["train"]), "val": columns(val["val"])}
    future = {split: np.full((len(rows["actions"]), 64, 3), np.nan, np.float32) for split, rows in data.items()}
    recover_archived(data, future)
    known = {split: int(np.isfinite(values[:, 0, 0]).sum()) for split, values in future.items()}
    jobs = []
    cache = folder / "world_cache"
    cache.mkdir(exist_ok=True)
    for split, rows in data.items():
        pending = np.flatnonzero(~np.isfinite(future[split][:, 0, 0]))
        for cid in np.unique(rows["context"][pending]):
            indices = pending[rows["context"][pending] == cid]
            saved = cache / f"{split}_{cid}.npz"
            if saved.exists():
                with np.load(saved) as file:
                    np.testing.assert_array_equal(file["indices"], indices)
                    future[split][indices] = file["tip"]
            else:
                jobs.append((split, int(cid), rows["physics_id"][cid].decode(), rows["goal"][cid],
                             indices, rows["actions"][indices], rows["cost"][indices]))
    print(f"Delta Dynamics world traces recovered: {known}; remaining context batches: {len(jobs)}", flush=True)
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for number, (split, cid, indices, points) in enumerate(pool.map(replay_world, jobs, chunksize=1), 1):
                temporary = cache / f"{split}_{cid}.part.npz"
                np.savez_compressed(temporary, indices=indices, tip=points)
                temporary.replace(cache / f"{split}_{cid}.npz")
                future[split][indices] = points
                if number % 50 == 0:
                    print(f"Delta Dynamics world replay {number}/{len(jobs)}", flush=True)
    temporary = path.with_suffix(".partial.h5")
    audit = {}
    with h5py.File(temporary, "w") as file:
        for split, rows in data.items():
            group = file.create_group(split)
            ids = rows["context"]
            before = rows["tip64"][ids].astype(np.float32)
            assert np.isfinite(future[split]).all()
            columns_to_write = {"previous": rows["previous_action"][ids], "tip": before,
                                "delta": rows["delta"] / LIMITS, "target": future[split] - before}
            for key, value in columns_to_write.items():
                group.create_dataset(key, data=np.asarray(value, dtype=np.float32), compression="lzf")
            audit[split] = {"rows": len(ids), "archive": known[split], "replayed": len(ids) - known[split]}
    temporary.replace(path)
    write(folder / "world_data.json", audit)
    return path


def fit_dynamics(folder, dataset):
    path = folder / "dynamics.pt"
    if path.exists() and (folder / "dynamics_fit.json").exists():
        return path
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED + 41)
    with h5py.File(dataset) as file:
        raw = {split: {k: torch.from_numpy(v[:]) for k, v in group.items()} for split, group in file.items()}
    scales = Normalizer.fit(raw["train"])
    rows = {split: scales.encode(values) for split, values in raw.items()}
    net = DeltaDynamics()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-5)
    train, val = rows["train"], rows["val"]
    best, results = float("inf"), []
    for epoch in range(1, 31):
        net.train()
        for ids in torch.randperm(len(train["target"]), generator=rng).split(256):
            batch = {key: values[ids] for key, values in train.items()}
            loss = (net(batch) - batch["target"]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            pred = torch.cat([net({key: val[key][i:i+512] for key in ("previous", "tip", "delta")})
                              for i in range(0, len(val["target"]), 512)])
            mean, std = scales.stats["target"]
            recovered = pred * std + mean
            rmse = float((recovered - raw["val"]["target"]).square().mean().sqrt())
        results.append({"epoch": epoch, "val_coordinate_rmse_m": rmse})
        if rmse < best:
            best = rmse
            torch.save({"weights": net.state_dict(), "normalizer": scales.stats, "epoch": epoch}, path)
    zero = float(raw["val"]["target"].square().mean().sqrt())
    write(folder / "dynamics_fit.json", {"coordinate_rmse_m": best, "zero_delta_trajectory_rmse_m": zero,
                                          "history": results})
    return path


NETWORKS = {}


@torch.inference_mode()
def dynamics_cost(path, previous, moves, goal):
    path = Path(path)
    if path not in NETWORKS:
        torch.set_num_threads(1)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = DeltaDynamics()
        model.load_state_dict(saved["weights"])
        NETWORKS[path] = model.eval(), Normalizer(saved["normalizer"])
    model, norm = NETWORKS[path]
    items = len(moves)
    tip = torch.as_tensor(previous["tip64"], dtype=torch.float32)
    batch = {"previous": torch.as_tensor(previous["action"], dtype=torch.float32).expand(items, -1),
             "tip": tip.expand(items, -1, -1),
             "delta": torch.from_numpy(((moves - previous["action"]) / LIMITS).astype(np.float32))}
    predicted = model(norm.encode(batch))
    mean, std = norm.stats["target"]
    world = (tip + predicted * std + mean).numpy()
    return np.linalg.norm(world - goal, axis=-1).min(axis=-1)
