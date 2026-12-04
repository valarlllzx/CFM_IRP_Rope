"""Compare refinement trained on complete successful paths against mixed positives."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
import math
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, environment, read, write
from scripts.mixed_refinement.evaluate import refinement_options
from scripts.mixed_refinement.split_eval import contexts
from scripts.mixed_refinement.success_chains import MIXED, OUT
from scripts.underfit_diagnosis.actor_audit import cases
from scripts.underfit_diagnosis.common import OUT as AUDIT, SEEDS, actor_path


BATCH = 128
BASE_EPOCHS = 72


def train(job, *, dataset=None, absolute=False):
    out, seed, epochs = job
    folder = out / "cfm" / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    dataset = out / "labels.h5" if dataset is None else dataset
    command = [sys.executable, "-m", "scripts.train_refine", "--dataset", str(dataset), "--out", str(folder),
               "--seed", str(seed), "--epochs", str(epochs), "--batch-size", str(BATCH), "--width", "128",
               "--threads", "1", "--learning-rate", ".0005", "--constant-lr",
               "--absolute-action" if absolute else "--physical-delta",
               "--physical-trajectory", "--save-epochs", *map(str, sorted({BASE_EPOCHS, epochs}))]
    with (folder / "train.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f"Trained success paths at seed {seed} through epoch {epochs}", flush=True)


def compare(job, *, unbounded=(), oracle_contexts=()):
    split, index, physics, goal, anchor, seed, critic, variants = job
    env = environment(physics)
    results = []
    for variant, path in variants.items():
        chosen = {"cfm": path, "critic": critic}
        previous = anchor
        best = anchor["cost"]
        hit_step = None
        rounds = feasible = outside = executed = numerical = 0
        probe = {}
        for step in range(1, 5):
            coordinates = [11877, seed, index, int(split == "val")]
            if step > 1:
                coordinates.append(step - 1)
            noise = int(np.random.SeedSequence(coordinates).generate_state(1)[0])
            moves, selected = refinement_options(env, chosen, previous, goal, noise,
                                                  limit_step=variant not in unbounded)
            feasible += len(moves)
            rounds += 1
            use_oracle = step == 1 and split == "val" and index in oracle_contexts
            if use_oracle:
                probe = {"oracle_hit": False, "oracle_first_hit": False, "oracle_feasible": len(moves)}
            if selected is None:
                continue
            action = moves[selected]
            outside += int(np.any(abs(action - previous["action"]) > LIMITS + 1e-8))
            trial = episode(env, goal, action, "ordinary", record_motion=True)
            executed += int(trial["executed"])
            numerical += int(trial["executed"] and not trial["valid"])
            if use_oracle:
                hits = [False] * len(moves)
                hits[selected] = trial.get("success", False)
                for index_other, other in enumerate(moves):
                    if index_other != selected:
                        hits[index_other] = episode(env, goal, other, "ordinary").get("success", False)
                probe.update(oracle_hit=any(hits), oracle_first_hit=hits[0])
            if trial["valid"]:
                best = min(best, trial["cost"])
                previous = trial
                if trial["success"]:
                    hit_step = step
                    break
        results.append({"split": split, "context": index, "seed": seed, "variant": variant,
                        "hit_step": hit_step, "best_gain_m": float(anchor["cost"] - best),
                        "proposals": 16 * rounds, "feasible": feasible, "outside_local": outside,
                        "executions": executed, "numerical": numerical, **probe})
    return results


def summarize(rows, variants=("mixed_72", "success_72", "success_matched")):
    summary = {}
    for split in ("train", "val"):
        section = summary[split] = {}
        for variant in variants:
            trials = [r for r in rows if r["split"] == split and r["variant"] == variant]
            section[variant] = {"attempts": len(trials), "first_hits": sum(r["hit_step"] == 1 for r in trials),
                                "hits_within_four": sum(r["hit_step"] is not None for r in trials),
                                "mean_best_gain_m": float(np.mean([r["best_gain_m"] for r in trials])),
                                **{key: sum(r[key] for r in trials) for key in
                                   ("proposals", "feasible", "outside_local", "executions", "numerical")}}
            probe = [r for r in trials if "oracle_hit" in r]
            if probe:
                section[variant]["oracle"] = {
                    "cases": len(probe), "any_hit": sum(r["oracle_hit"] for r in probe),
                    "first_hit": sum(r["oracle_first_hit"] for r in probe),
                    "ranked_hit": sum(r["hit_step"] == 1 for r in probe),
                }
    return summary


def comparison_states():
    states = [row for row in cases() if row[0] == "train"]
    states.extend(row for row in contexts(MIXED / "expanded_bank.h5") if row[0] == "val")
    return states


def evaluate(jobs, workers, *, unbounded=(), oracle_contexts=()):
    results = []
    run = partial(compare, unbounded=unbounded, oracle_contexts=oracle_contexts)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, rows in enumerate(pool.map(run, jobs, chunksize=3), start=1):
            results.extend(rows)
            if index % 100 == 0:
                print(f"{index}/{len(jobs)} paired states and seeds evaluated", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    with (h5py.File(args.out / "labels.h5") as success,
          h5py.File(MIXED / "expanded_labels.h5") as mixed):
        success_batches = math.ceil(len(success["train/mixed/action"]) / BATCH)
        mixed_batches = math.ceil(len(mixed["train/mixed/action"]) / BATCH)
    epochs = round(BASE_EPOCHS * mixed_batches / success_batches)
    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        list(pool.map(train, [(args.out, seed, epochs) for seed in SEEDS]))
    current = read(MIXED / "expanded/selection.json")["selected"]
    jobs = []
    states = comparison_states()
    for seed in SEEDS:
        checkpoints = args.out / "cfm" / f"seed{seed}"
        variants = {"mixed_72": actor_path(AUDIT, "base", seed),
                    "success_72": checkpoints / f"epoch{BASE_EPOCHS:03}.pt",
                    "success_matched": checkpoints / f"epoch{epochs:03}.pt"}
        jobs.extend((*row, seed, current[str(seed)]["critic"], variants) for row in states)
    results = evaluate(jobs, args.workers)
    summary = summarize(results)
    write(args.out / "evaluation.json", {"summary": summary, "updates": {
        "mixed_72": mixed_batches * BASE_EPOCHS, "success_72": success_batches * BASE_EPOCHS,
        "success_matched": success_batches * epochs}, "matched_epochs": epochs, "rows": results})
    print(summary, flush=True)


if __name__ == "__main__":
    main()
