"""Small-label memorization, Euler step sweep and local action perturbations."""

import argparse
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import RolloutIndex
from envs.config import config
from scripts.diagnosis.common import OUT, THRESHOLD, quantiles, stats, write
from scripts.diagnosis.replay import replay


STEPS = (8, 16, 32, 64, 128)
NOISE = (0.005, 0.01, 0.02, 0.05)


def fit(goals, actions, scale=None):
    import torch
    from datasets.dataset import Normalizer
    from models.initial_cfm import InitialCFM
    from models.policy import Policy

    torch.manual_seed(81)
    generator = torch.Generator().manual_seed(81)
    rows = {"goal": torch.from_numpy(goals), "action": torch.from_numpy(actions)}
    normalizer = Normalizer.fit(rows)
    if scale is not None:
        for key, (mean, _) in normalizer.stats.items():
            normalizer.stats[key] = (mean, torch.from_numpy(scale[key]))
    normalized = normalizer.encode(rows)
    repetitions = 96 // len(goals)
    batch = {key: value.repeat(repetitions, 1) for key, value in normalized.items()}
    model = InitialCFM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)

    def probe():
        return model.loss(batch, torch.Generator().manual_seed(866)).item()

    before = probe()
    for _ in range(1700):
        optimizer.zero_grad(set_to_none=True)
        model.loss(batch, generator).backward()
        optimizer.step()
    return Policy(model.eval(), normalizer, ("goal",), "initial"), [before, probe()]


def precision_plan():
    import torch
    from models.policy import load_policy

    torch.set_num_threads(1)
    rng = np.random.default_rng(81)
    with h5py.File("data/initial/pilot.h5") as file:
        pool = file["train/A"]
        goals, actions = pool["goal"][:], pool["action"][:]
    indices = []
    for i in rng.permutation(len(goals)):
        if all(np.linalg.norm(goals[i] - goals[j]) >= 0.30 for j in indices):
            indices.append(i)
        if len(indices) == 6:
            break
    if len(indices) != 6:
        raise ValueError("need six spatially separated samples")
    train_g, train_a = goals[indices], actions[indices]
    scale = {"goal": goals.std(0), "action": actions.std(0)}
    with np.load("data/workspace.npz") as file:
        heldout = file["goals"]
    prod_goals = heldout[np.random.default_rng(433).choice(len(heldout), 24, replace=False)]
    one, one_losses = fit(train_g[:1], train_a[:1], scale)
    six, six_losses = fit(train_g, train_a)
    prod = load_policy(Path("runs/seed17/initial/checkpoint.pt"))
    experiment = {
        "one": (one, train_g[:1], train_a[:1], one_losses),
        "six": (six, train_g, train_a, six_losses),
        "formal17": (prod, prod_goals, None, None),
    }
    plan = []
    for name, (policy, targets, reference, losses) in experiment.items():
        for step in STEPS:
            count = 4 if name == "formal17" else (50 if step == 16 else 12)
            # Torch's normal sampler can change its output with batch shape.
            # Keep its shape fixed across Euler steps and take the desired prefix after sampling.
            shape = 4 if name == "formal17" else 50
            generated = np.stack([policy.propose({"goal": goal}, torch.Generator().manual_seed(72000 + i),
                                                 step, shape)[:count] for i, goal in enumerate(targets)])
            plan.append((name, step, targets, generated, reference, losses))
    return plan, indices


def rms(actions, reference):
    delta = actions - reference
    return {"angle_rad": quantiles(np.sqrt(np.mean(delta[..., :9] ** 2, axis=-1))),
            "duration_s": quantiles(np.sqrt(np.mean(delta[..., 9:] ** 2, axis=-1)))}


def run_precision(workers):
    plan, ids = precision_plan()
    all_goals = np.concatenate([np.repeat(row[2], row[3].shape[1], axis=0) for row in plan])
    all_actions = np.concatenate([row[3].reshape(-1, 12) for row in plan])
    response = replay(all_actions, all_goals, workers)
    summary = {"pilot_label_indices": [int(i) for i in ids], "experiments": {}}
    arrays = {}
    offset = 0
    references = {name: batch for name, steps, _, batch, _, _ in plan if steps == 128}
    for name, step, goals, batch, truth, losses in plan:
        n = batch.shape[0] * batch.shape[1]
        res = response[offset:offset+n].reshape(batch.shape[0], batch.shape[1], 3)
        matched_n = references[name].shape[1]
        results = summary["experiments"].setdefault(name, {"losses": losses, "targets": goals.tolist(), "steps": {}})
        row = {"all": stats(res[..., 0].ravel()), "matched": stats(res[:, :matched_n, 0].ravel()),
               "per_goal": [stats(per_goal[:, 0]) for per_goal in res],
               "rejected_by_constraints": int((res[..., 2] == 0).sum()),
               "integration_rms_vs_128": rms(batch[:, :matched_n], references[name])}
        if truth is not None:
            row["rms_vs_label"] = rms(batch, truth[:, None])
        results["steps"][str(step)] = row
        arrays.update({f"{name}_{step}_actions": batch, f"{name}_{step}_response": res})
        offset += n
    # Re-execute exact training labels to identify precision loss due to sampling.
    six = next(row for row in plan if row[0] == "six")
    label_result = replay(six[4], six[2], workers)
    summary["exact_labels"] = stats(label_result[:, 0])
    arrays["exact_label_response"] = label_result
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "precision_raw.npz", **arrays)
    write("precision", summary)
    print("Precision replay completed.", flush=True)


def run_perturbation(workers):
    settings = config("dataset")
    rng = np.random.default_rng(8257)
    with h5py.File("data/raw/test.h5") as file:
        index = RolloutIndex(file["A"], settings, file.attrs["control_dt"])
    with np.load("data/workspace.npz") as file:
        goal_pool = file["goals"]
    chosen = set()
    anchors = []
    for goal_id in rng.permutation(len(goal_pool)):
        matches = list(index.neighbors(goal_pool[goal_id], 0.02))
        available = sorted(set(matches) - chosen)
        if available:
            action_id = int(rng.choice(available))
            chosen.add(action_id)
            anchors.append((int(goal_id), action_id))
        if len(anchors) == 40:
            break
    assert len(anchors) == 40
    goals = goal_pool[[pair[0] for pair in anchors]]
    actions = index.actions[[pair[1] for pair in anchors]]
    schemes = {"reference": actions[:, None, :]}
    for key, section in (("angle", slice(0, 9)), ("duration", slice(9, 12))):
        noise = rng.normal(size=(len(anchors), 4, 12))
        for sigma in NOISE:
            perturbed = np.repeat(actions[:, None, :], 4, axis=1).astype(float)
            perturbed[..., section] += sigma * noise[..., section]
            schemes[f"{key}_{sigma:g}"] = perturbed
    values = replay(np.concatenate([a.reshape(-1, 12) for a in schemes.values()]),
                    np.concatenate([np.repeat(goals, a.shape[1], axis=0) for a in schemes.values()]), workers)
    result = {"anchors": anchors, "conditions": {}}
    arrays = {"goals": goals, "reference_actions": actions}
    start = 0
    for name, action in schemes.items():
        n = len(anchors) * action.shape[1]
        measurements = values[start:start+n].reshape(len(anchors), action.shape[1], 3)
        if name == "reference":
            base = measurements[:, :1, 0]
            assert (base <= THRESHOLD).all()
        errors = measurements[..., 0]
        increase = errors - base
        result["conditions"][name] = dict(stats(errors.ravel()), change_m=quantiles(increase.ravel()),
                                          rejected=int((measurements[..., 2] == 0).sum()),
                                          numeric_failure=int(((measurements[..., 2] == 1) & ~np.isfinite(errors)).sum()),
                                          rise_above_3cm=int((errors > THRESHOLD).sum()))
        arrays[f"{name}_response"] = measurements
        arrays[f"{name}_actions"] = action
        start += n
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "perturbation_raw.npz", **arrays)
    write("perturbation", result)
    print("Action perturbation replay completed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("precision", "perturbation"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    {"precision": run_precision, "perturbation": run_perturbation}[args.experiment](args.workers)


if __name__ == "__main__":
    main()
