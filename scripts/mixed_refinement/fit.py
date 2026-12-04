"""Continue compatible v2 weights on the pooled and then expanded response banks."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np
import torch

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import FEATURES, LIMITS, environment, model, read, sample, write
from scripts.diagnosis_v2.critic import file_for, fit_bank
from scripts.diagnosis_v2.features import observation, state_arrays, transform
from scripts.mixed_refinement.common import EPOCHS, OUT, SEEDS, STAGES, V2_OUT


def pack(out, stage):
    target = out / f"{stage}_labels.h5"
    partial = target.with_suffix(".partial.h5")
    with h5py.File(partial, "w") as file:
        for split in ("train", "val"):
            name = stage if split == "train" else "pooled"
            with h5py.File(out / f"{name}_bank.h5") as source:
                fold = source[split]
                mask = fold["candidates/positive"][:]
                ids = fold["candidates/context_id"][:][mask]
                assert np.array_equal(fold["states/context_id"][:], np.arange(len(fold["states/goal"])))
                info = transform(state_arrays(fold["states"]), "A")
                group = file.create_group(f"{split}/mixed")
                for key in FEATURES:
                    group.create_dataset(key, data=info[key][ids].astype(np.float32), compression="lzf")
                group.create_dataset("action", data=fold["candidates/candidate_delta"][:][mask].astype(np.float32),
                                     compression="lzf")
    partial.replace(target)


def actor(job):
    out, stage, seed, origin = job
    folder = out / stage / f"seed{seed}" / "cfm"
    if all((folder / f"epoch{epoch:03}.pt").is_file() for epoch in EPOCHS) and (folder / "metrics.json").is_file():
        return
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset", str(out / f"{stage}_labels.h5"),
               "--out", str(folder), "--seed", str(seed), "--init-checkpoint", str(origin),
               "--physical-delta", "--physical-trajectory", "--batch-size", "128",
               "--threads", "1", "--learning-rate", "0.0005" if stage == "pooled" else "0.00035",
               "--epochs", str(EPOCHS[-1]), "--save-epochs", *map(str, EPOCHS)]
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"{stage} CFM seed {seed} continued", flush=True)


def validate(job):
    path, state, seed = job
    goal = state["goal"]
    parent = state["previous"]
    features = observation(goal, parent, "A")
    deltas = np.clip(sample(model(path), features, seed, 16), -LIMITS, LIMITS)
    env = environment(state["physics"])
    for action in deltas + parent["action"]:
        measured = episode(env, goal, action, "ordinary")
        if measured["executed"]:
            break
    return int(measured.get("success", False)), (parent["cost"] - measured["cost"]) if measured["valid"] else 0.0


def validation_states(out):
    rng = np.random.default_rng(30123)
    with h5py.File(out / "pooled_bank.h5") as file:
        rows = file["val/states"]
        pools = rows["source_pool"][:]
        chosen = []
        for source in np.unique(pools):
            eligible = np.flatnonzero(pools == source)
            chosen.extend(rng.choice(eligible, min(24, len(eligible)), replace=False))
        output = []
        for i in chosen:
            previous = {"action": rows["previous_action"][i], "trajectory": rows["previous_trajectory"][i],
                        "error_vector": rows["previous_error"][i], "cost": rows["previous_cost"][i],
                        **{key: rows[key][i] for key in ("tip64", "tcp64", "pose64")},
                        **dict(zip(("horizontal_m", "chord_m", "speed_m_s"), rows["far_metrics"][i]))}
            output.append({"goal": rows["goal"][i], "previous": previous,
                           "physics": rows["physics_id"][i].decode()})
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out, stage = args.out, args.stage
    torch.set_num_threads(1)
    pack(out, stage)
    if stage == "pooled":
        old = read(V2_OUT / "phase3/model_selection.json")["selected"]["ordinary"]["cfm"]
        cfm = {seed: Path(old[str(seed)]["checkpoint"]) for seed in SEEDS}
        critics = {seed: file_for(V2_OUT, "ordinary", seed) for seed in SEEDS}
    else:
        pooled = read(out / "pooled/selection.json")["selected"]
        cfm = {seed: Path(pooled[str(seed)]["cfm"]) for seed in SEEDS}
        critics = {seed: Path(pooled[str(seed)]["critic"]) for seed in SEEDS}
    critic_files = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        training = [workers.submit(actor, (out, stage, seed, cfm[seed])) for seed in SEEDS]
        for seed in SEEDS:
            path = out / stage / f"seed{seed}" / "critic/checkpoint.pt"
            if not path.is_file():
                stats = fit_bank(out / f"{stage}_bank.h5", out / "pooled_bank.h5", path, "A", seed,
                                 initial=critics[seed], rate=.0005 if stage == "pooled" else .00035, epochs=40)
                print(f"{stage} Critic seed {seed}: {stats}", flush=True)
            critic_files[seed] = path
        for future in training:
            future.result()
    states = validation_states(out)
    plan = []
    for seed in SEEDS:
        for epoch in EPOCHS:
            checkpoint = out / stage / f"seed{seed}" / f"cfm/epoch{epoch:03}.pt"
            plan.extend((seed, epoch, checkpoint, state, 30124 + i + seed) for i, state in enumerate(states))
    validation = {}
    with ProcessPoolExecutor(max_workers=6) as workers:
        jobs = [(checkpoint, state, noise) for _, _, checkpoint, state, noise in plan]
        for (seed, epoch, checkpoint, _, _), result in zip(plan, workers.map(validate, jobs, chunksize=3)):
            validation.setdefault((seed, epoch, str(checkpoint)), []).append(result)
    stats, selected = [], {}
    for (seed, epoch, checkpoint), values in validation.items():
        hits, change = np.asarray(values).T
        stats.append({"seed": seed, "epoch": epoch, "cfm": checkpoint, "critic": str(critic_files[seed]),
                      "contexts": len(hits), "hits": int(hits.sum()), "mean_improvement_m": float(change.mean())})
    for seed in SEEDS:
        selected[str(seed)] = max((row for row in stats if row["seed"] == seed),
                                  key=lambda row: (row["hits"], row["mean_improvement_m"], -row["epoch"]))
    write(out / stage / "selection.json", {"selected": selected, "all": stats})
    print(stage, selected, flush=True)


if __name__ == "__main__":
    main()
