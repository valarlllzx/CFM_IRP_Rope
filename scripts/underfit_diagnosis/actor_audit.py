"""Fixed-noise CFM losses and paired one-step execution on the expanded data."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import torch

from datasets.dataset import load_rows
from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import LIMITS, environment, model, read, sample, write
from scripts.diagnosis_v2.critic import load as load_critic, score
from scripts.diagnosis_v2.features import observation
from scripts.underfit_diagnosis.common import CONTEXTS, OUT, SEEDS, SOURCE, SPLITS, actor_path
from scripts.underfit_diagnosis.fit import PHASES, VARIANTS


CRITICS = {}


def probe_loss(path, labels):
    policy = model(path)
    fields = (*policy.features, "action")
    results = {}
    for split in SPLITS:
        rows = policy.normalizer.encode(load_rows(labels, split, fields))
        n = len(rows["action"])
        values = []
        for draw in (1721, 1722, 1723, 1724):
            rng = torch.Generator().manual_seed(draw)
            total = 0.
            with torch.inference_mode():
                for start in range(0, n, 256):
                    batch = {key: tensor[start:start+256] for key, tensor in rows.items()}
                    total += float(policy.model.loss(batch, rng)) * len(batch["action"])
            values.append(total / n)
        results[split] = float(np.mean(values))
    return results


def cases():
    rng = np.random.default_rng(11877)
    with h5py.File(SOURCE / "expanded_bank.h5") as file:
        for split in SPLITS:
            group = file[f"{split}/states"]
            arrays = {key: dataset[:] for key, dataset in group.items()}
            pools = arrays["source_pool"]
            chosen = []
            for source in sorted(np.unique(pools)):
                candidates = np.flatnonzero(pools == source)
                chosen.extend(rng.choice(candidates, CONTEXTS // 2, replace=False))
            for i in chosen:
                geom = arrays["far_metrics"][i]
                parent = {"action": arrays["previous_action"][i], "trajectory": arrays["previous_trajectory"][i],
                          "error_vector": arrays["previous_error"][i], "cost": float(arrays["previous_cost"][i]),
                          "horizontal_m": geom[0], "chord_m": geom[1], "speed_m_s": geom[2],
                          **{key: arrays[key][i] for key in ("tip64", "tcp64", "pose64")}}
                yield split, int(i), arrays["physics_id"][i].decode(), arrays["goal"][i], parent


def replay(job):
    key, split, index, physics, goal, parent, path, variant, seed, critic_path, oracle = job
    env = environment(physics)
    policy = model(path)
    obs = observation(goal, parent, variant)
    noise = int(np.random.SeedSequence([11877, seed, index, int(split == "val")]).generate_state(1)[0])
    proposed = np.clip(sample(policy, obs, noise, 16), -LIMITS, LIMITS)
    actions = proposed + parent["action"]
    indices = []
    for i, action in enumerate(actions):
        try:
            env.space.plan(action)
        except ValueError:
            continue
        indices.append(i)
    if not indices:
        return key, split, seed, index, False, 0., {"feasible": 0, "hit_candidates": 0, "first_hit": False}
    if critic_path not in CRITICS:
        CRITICS[critic_path] = load_critic(critic_path)
    critic, scales = CRITICS[critic_path]
    gains, _ = score(critic, scales, observation(goal, parent, "A"), proposed[indices])
    selected = indices[int(gains.argmax())]
    result = episode(env, goal, actions[selected], "ordinary")
    improvement = parent["cost"] - result["cost"] if result["valid"] else 0.
    hit = result.get("success", False)
    candidates = {}
    if oracle:
        hits = {selected: hit}
        for i in indices:
            if i != selected:
                hits[i] = episode(env, goal, actions[i], "ordinary").get("success", False)
        candidates = {"feasible": len(indices), "hit_candidates": sum(hits.values()), "first_hit": hits[indices[0]]}
    return key, split, seed, index, hit, improvement, candidates


def models(out, phase):
    parent = read(SOURCE / "expanded/selection.json")["selected"]
    names = ("current", *PHASES[1]) if phase == 1 else PHASES[phase]
    if phase == 3:
        names = (*names, "long@120")
    for name in names:
        seeds = (17,) if phase == 3 else SEEDS
        for seed in seeds:
            control = parent[str(seed)]
            if name == "current":
                yield name, seed, Path(control["cfm"]), "A", SOURCE / "expanded_labels.h5"
            else:
                experiment = name.split("@")[0]
                version = 120 if name == "long@120" else 72
                variant = VARIANTS.get(experiment, "A")
                labels = out / f"{experiment}.h5" if experiment in VARIANTS else SOURCE / "expanded_labels.h5"
                yield name, seed, actor_path(out, experiment, seed, version), variant, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", type=int, choices=PHASES)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--candidate-oracle", action="store_true", help="Replay all feasible deployed candidates in phase 1.")
    args = parser.parse_args()
    if args.candidate_oracle and args.phase != 1:
        parser.error("--candidate-oracle requires phase 1")
    torch.set_num_threads(1)
    current = read(SOURCE / "expanded/selection.json")["selected"]
    plan = list(models(args.out, args.phase))
    if args.candidate_oracle:
        plan = [item for item in plan if item[0] == "current"]
    histories = {}
    for name, seed, path, variant, labels in plan:
        histories.setdefault(name, {})[seed] = probe_loss(path, labels)
    states = list(cases())
    jobs = [(name, *state, path, variant, seed, Path(current[str(seed)]["critic"]), args.candidate_oracle)
            for name, seed, path, variant, _ in plan for state in states]
    stats = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, split, seed, index, hit, correction, candidates in pool.map(replay, jobs, chunksize=3):
            stats.setdefault(name, {}).setdefault(split, []).append({
                "seed": seed, "context": index, "hit": hit, "gain_m": correction,
                **(candidates if args.candidate_oracle else {})})
    name = "candidate_oracle" if args.candidate_oracle else f"actor_phase{args.phase}"
    write(args.out / f"{name}.json", {"fixed_probe_loss": histories, "simulation": stats})
    print(f"Phase {args.phase} actor audit complete", flush=True)


if __name__ == "__main__":
    main()
