"""Distinguish recorded success labels from one-step policy success by split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, environment, model, read, sample, write
from scripts.diagnosis_v2.critic import load as load_critic, score
from scripts.diagnosis_v2.features import observation
from scripts.mixed_refinement.common import OUT, SEEDS, STAGES


CRITICS = {}


def labels(path):
    result = {}
    with h5py.File(path) as bank:
        for split, group in bank.items():
            candidates = group["candidates"]
            valid, positive, success = (candidates[key][:] for key in ("valid", "positive", "success"))
            result[split] = {"states": len(group["states/goal"]), "valid": int(valid.sum()),
                             "success": int((valid & success).sum()), "positive": int(positive.sum()),
                             "positive_hit": int((positive & success).sum()),
                             "states_with_hit": len(np.unique(candidates["context_id"][:][valid & success]))}
    return result


def contexts(path):
    with h5py.File(path) as bank:
        for split, group in bank.items():
            states = group["states"]
            raw = {key: dataset[:] for key, dataset in states.items()}
            for i, goal in enumerate(raw["goal"]):
                record = {"action": raw["previous_action"][i], "trajectory": raw["previous_trajectory"][i],
                          "error_vector": raw["previous_error"][i], "cost": float(raw["previous_cost"][i]),
                          **{key: raw[key][i] for key in ("tip64", "tcp64", "pose64")}}
                record.update(zip(("horizontal_m", "chord_m", "speed_m_s"), raw["far_metrics"][i]))
                yield split, i, raw["physics_id"][i].decode(), goal, record


def run(job):
    split, index, physics, goal, previous, selection = job
    env = environment(physics)
    obs = observation(goal, previous, "A")
    rows = []
    for seed in SEEDS:
        chosen = selection[str(seed)]
        policy = model(Path(chosen["cfm"]))
        path = chosen["critic"]
        if path not in CRITICS:
            CRITICS[path] = load_critic(Path(path))
        critic, scales = CRITICS[path]
        noise = int(np.random.SeedSequence([8577, seed, index, int(split == "val")]).generate_state(1)[0])
        proposals = np.clip(sample(policy, obs, noise, 16), -LIMITS, LIMITS)
        actions = proposals + previous["action"]
        indices = []
        for i, action in enumerate(actions):
            try:
                env.space.plan(action)
            except ValueError:
                continue
            indices.append(i)
        observed = []
        if indices:
            predicted, _ = score(critic, scales, obs, proposals[indices])
            ranked = indices[int(predicted.argmax())]
            first = episode(env, goal, actions[indices[0]], "ordinary")
            last = first if ranked == indices[0] else episode(env, goal, actions[ranked], "ordinary")
            observed = [first, last]
        for i, method in enumerate(("cfm_first", "cfm_critic")):
            trial = observed[i] if observed else {"valid": False, "executed": False}
            rows.append({"split": split, "context": index, "seed": seed, "method": method,
                         "hit": trial.get("success", False), "valid": trial["valid"], "executed": trial["executed"],
                         "improved": trial["valid"] and trial["cost"] < previous["cost"] - .001})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--stage", choices=STAGES, default="expanded")
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--labels-only", action="store_true")
    args = parser.parse_args()
    base = args.out / f"{args.stage}_bank.h5"
    counts = labels(base)
    if args.labels_only:
        print(counts, flush=True)
        return
    selection = read(args.out / args.stage / "selection.json")["selected"]
    results = {"labels": counts, "policy": {}}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        jobs = [(*row, selection) for row in contexts(base)]
        for i, block in enumerate(pool.map(run, jobs, chunksize=3), start=1):
            rows.extend(block)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} contexts replayed", flush=True)
    for split in counts:
        results["policy"][split] = {}
        for method in ("cfm_first", "cfm_critic"):
            chosen = [r for r in rows if r["split"] == split and r["method"] == method]
            assert len(chosen) == counts[split]["states"] * len(SEEDS)
            results["policy"][split][method] = dict(attempts=len(chosen), **{
                key: sum(r[key] for r in chosen) for key in ("hit", "valid", "executed", "improved")})
    write(args.out / "evaluation" / f"{args.stage}_split_single_step.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
