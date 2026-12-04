"""Evaluate 1/16/64-context memorization with physical replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import FEATURES, LIMITS, OUT, TASKS, V1, environment, sample, write


def run(job):
    import torch
    from datasets.dataset import Normalizer
    from models.policy import Policy, get_model

    task, size = job
    torch.set_num_threads(1)
    names = (*FEATURES, "action", "next_action", "episode_id")
    with h5py.File(V1 / f"{task}_refinement.h5") as file:
        root = file["train"]
        data = {name: np.concatenate([group[name][:] for group in root.values()]) for name in names}
        physics = np.concatenate([np.repeat(name, len(group["goal"])) for name, group in root.items()])
    rng = np.random.default_rng(4541)
    _, starts = np.unique(data["episode_id"], return_index=True)
    ids = rng.permutation(starts)[:size]
    assert len(ids) == size
    raw = {key: torch.from_numpy(data[key]) for key in (*FEATURES, "action")}
    scaling = Normalizer.fit(raw)
    selected = {key: values[ids] for key, values in raw.items()}
    cases = []
    losses = {}
    policies = {}
    for kind in ("mlp", "refine"):
        torch.manual_seed(617)
        batches = torch.Generator().manual_seed(549)
        noise = torch.Generator().manual_seed(550)
        ann = get_model(kind, 128, "full", 18)
        optimizer = torch.optim.AdamW(ann.parameters(), lr=0.002)
        normalized = scaling.encode(selected)

        def probe():
            return ann.loss(normalized, torch.Generator().manual_seed(553)).item()

        before = probe()
        for _ in range(1800):
            indices = torch.randint(size, (64,), generator=batches)
            batch = {k: values[indices] for k, values in normalized.items()}
            optimizer.zero_grad(set_to_none=True)
            ann.loss(batch, noise).backward()
            optimizer.step()
        ann.eval()
        losses[kind] = [before, probe()]
        policies[kind] = Policy(ann, scaling, FEATURES, kind)
    for i in ids:
        env = environment(physics[i])
        features = {key: data[key][i] for key in FEATURES}
        goal, previous = features["goal"], features["previous"]
        baseline = episode(env, goal, previous, task)
        expert = episode(env, goal, data["next_action"][i], task)
        assert baseline["valid"] and not baseline["success"] and expert["valid"]
        outputs = {}
        for kind, policy in policies.items():
            residuals = sample(policy, features, 1833 + int(i), 1 if kind == "mlp" else 20)
            actual = np.clip(residuals, -LIMITS, LIMITS)
            trials = [episode(env, goal, previous + delta, task) for delta in actual]
            errors = [r["cost"] for r in trials if r["valid"]]
            outputs[kind] = {"proposals": len(trials), "valid": len(errors), "cost_m": errors,
                             "hit": sum(r["valid"] and r["success"] for r in trials)}
        cases.append({"physics": physics[i], "episode_id": int(data["episode_id"][i]),
                      "previous_cost_m": baseline["cost"], "expert_cost_m": expert["cost"],
                      "expert_hit": expert["success"], **outputs})
    print(f"overfit {task} {size}: {len(cases)} physical comparisons", flush=True)
    return task, size, {"losses": losses, "cases": cases}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    result = {task: {} for task in TASKS}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, size, data in pool.map(run, [(t, n) for t in TASKS for n in (1, 16, 64)]):
            result[task][size] = data
    write(OUT / "phase1/overfit.json", result)


if __name__ == "__main__":
    main()
