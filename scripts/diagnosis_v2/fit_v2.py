"""Phase 3 positive-label training and physical validation checkpoint selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, OUT, SEEDS, TASKS, environment, model, sample, write
from scripts.diagnosis_v2.features import REPRESENTATIONS, observation


EPOCHS = (30, 60, 120)
VALIDATION_CONTEXTS = 32


def folder(out, task, variant, kind, seed):
    return out / "phase3/models" / task / variant / kind / f"seed{seed}"


def train(job):
    out, task, variant, kind, seed = job
    path = folder(out, task, variant, kind, seed)
    if all((path / f"epoch{epoch:03}.pt").is_file() for epoch in EPOCHS) and (path / "metrics.json").is_file():
        return
    path.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset",
               str(out / "phase3/datasets" / f"{task}_{variant}.h5"), "--out", str(path),
               "--seed", str(seed), "--batch-size", "128", "--epochs", str(EPOCHS[-1]), "--threads", "1",
               "--save-epochs", *map(str, EPOCHS)]
    if kind == "mlp":
        command.append("--regression")
    if variant != "A_z":
        command.append("--physical-delta")
    if variant not in ("A_z", "A_delta"):
        command.append("--physical-trajectory")
    with (path / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print(f"Phase 3 {task} {variant} {kind} seed {seed}", flush=True)


def validate(job):
    out, task, variant, kind, seed, epoch, context = job
    env = environment(context["physics_id"])
    previous = context["previous"]
    goal = np.asarray(context["goal"])
    obs = observation(goal, previous, variant)
    path = folder(out, task, variant, kind, seed) / f"epoch{epoch:03}.pt"
    noise = int(np.random.SeedSequence([9621, seed, context["context_id"]]).generate_state(1)[0])
    proposals = sample(model(path), obs, noise, 1 if kind == "mlp" else 16)
    for action in np.asarray(previous["action"]) + np.clip(proposals, -LIMITS, LIMITS):
        result = episode(env, goal, action, task)
        if result["executed"]:
            break
    improvement = previous["cost"] - result["cost"] if result["valid"] else 0
    return (task, variant, kind, seed, epoch), (result.get("success", False), improvement)


def selection(out, jobs, workers):
    states = {}
    for task in TASKS:
        with h5py.File(out / "phase2" / f"{task}_bank.h5") as bank:
            rows = bank["val/states"]
            rng = np.random.default_rng(20941)
            ids = rng.choice(len(rows["goal"]), VALIDATION_CONTEXTS, replace=False)
            states[task] = []
            for i in ids:
                horizontal, chord, speed = rows["far_metrics"][i]
                previous = {
                    "action": rows["previous_action"][i], "trajectory": rows["previous_trajectory"][i],
                    "error_vector": rows["previous_error"][i], "cost": rows["previous_cost"][i],
                    "tip64": rows["tip64"][i], "tcp64": rows["tcp64"][i], "pose64": rows["pose64"][i],
                    "horizontal_m": horizontal, "chord_m": chord, "speed_m_s": speed,
                }
                states[task].append({"goal": rows["goal"][i], "physics_id": rows["physics_id"][i].decode(),
                                     "context_id": int(i), "previous": previous})
    metrics = {}
    tests = [(o, task, variant, kind, seed, epoch, row)
             for o, task, variant, kind, seed in jobs for epoch in EPOCHS for row in states[task]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, result in pool.map(validate, tests, chunksize=3):
            metrics.setdefault(key, []).append(result)
    output = []
    for (task, variant, kind, seed, epoch), results in metrics.items():
        hits, changes = np.asarray(results).T
        output.append({"task": task, "variant": variant, "kind": kind, "seed": seed, "epoch": epoch,
                       "contexts": len(hits), "hits": int(hits.sum()),
                       "improvement_rate": float(np.mean(changes > .001)),
                       "mean_improvement_m": float(changes.mean())})
    return output


def best(records):
    return max(records, key=lambda row: (row["hits"], row["mean_improvement_m"], -row["epoch"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    out = args.out
    primary = [(out, task, variant, "cfm", 17) for task in TASKS for variant in REPRESENTATIONS
               if task == "far" or variant != "B6"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(train, primary))
    compare = selection(out, primary, args.workers)
    chosen = {task: best([row for row in compare if row["task"] == task])["variant"] for task in TASKS}
    write(out / "phase3/representation_selection.json", {"variants": chosen, "validation": compare})
    print("Phase 3 selected representations:", chosen, flush=True)
    remaining = [(out, task, chosen[task], kind, seed) for task in TASKS for kind in ("cfm", "mlp")
                 for seed in SEEDS if kind == "mlp" or seed != 17]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(train, remaining))
    more = selection(out, remaining, args.workers)
    picked = {}
    for task in TASKS:
        picked[task] = {}
        for kind in ("cfm", "mlp"):
            picked[task][kind] = {}
            for seed in SEEDS:
                record = best([r for r in compare + more if (r["task"], r["variant"], r["kind"], r["seed"])
                               == (task, chosen[task], kind, seed)])
                picked[task][kind][str(seed)] = dict(record, checkpoint=str(
                    folder(out, task, chosen[task], kind, seed) / f"epoch{record['epoch']:03}.pt"))
    write(out / "phase3/model_selection.json", {"selected": picked, "validation": compare + more})


if __name__ == "__main__":
    main()
