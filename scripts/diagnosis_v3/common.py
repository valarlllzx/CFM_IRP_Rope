"""Shared data and policy operations for the v3 experiments."""

from pathlib import Path

import h5py
import numpy as np

from models.policy import ABSOLUTE_ACTION
from scripts.chain_experiment.task import episode
from scripts.diagnosis_v2.common import ENVIRONMENTS, LIMITS, model, paired_interval, read, sample, write
from scripts.diagnosis_v2.common import environment as build_environment
from scripts.diagnosis_v2.critic import load as load_critic, score
from scripts.diagnosis_v2.features import observation
from scripts.mixed_refinement.common import JOINT_OUT, OUT as MIXED, SOURCE_POOLS
from scripts.mixed_refinement.success_chains import OUT as SUCCESS
from scripts.mixed_refinement.absolute_experiment import OUT as ABSOLUTE


OUT = Path("runs/diagnosis_v3")
SEED = 17
CRITICS = {}


def environment(name):
    if name in ENVIRONMENTS:
        env = ENVIRONMENTS.pop(name)
        ENVIRONMENTS[name] = env
        return env
    if len(ENVIRONMENTS) >= 2:
        ENVIRONMENTS.pop(next(iter(ENVIRONMENTS)))
    return build_environment(name)


def selected(seed=SEED):
    row = read(MIXED / "expanded/selection.json")["selected"][str(seed)]
    return Path(row["cfm"]), Path(row["critic"])


def stable_seed(*values):
    return 1 + int(np.random.SeedSequence(values).generate_state(1)[0] % (2**31 - 2))


def goal_key(goal):
    return tuple(np.rint(np.asarray(goal, dtype=float) * 1e6).astype(int))


def existing_goals():
    with h5py.File(MIXED / "expanded_bank.h5") as file:
        return {goal_key(goal) for split in ("train", "val") for goal in file[f"{split}/states/goal"][:]}


def goal_pool(split, per_source, seed, excluded=()):
    """Distinct goals from the specified spatial split, drawn across its physics settings."""
    rng = np.random.default_rng(seed)
    seen = set(excluded)
    result = []
    for source in reversed(SOURCE_POOLS):
        with h5py.File(JOINT_OUT / f"{source}_5_labels.h5") as file:
            groups = [(name, rng.permutation(np.unique(g["goal"][:], axis=0)))
                      for name, g in file[split].items()]
        groups = [(name, iter(goals)) for name, goals in groups]
        added = 0
        while groups and added < per_source:
            next_groups = []
            for name, goals in groups:
                for goal in goals:
                    key = goal_key(goal)
                    if key not in seen:
                        seen.add(key)
                        result.append((source, name, goal.tolist()))
                        added += 1
                        next_groups.append((name, goals))
                        break
                if added == per_source:
                    break
            groups = next_groups
        if added < per_source:
            raise ValueError(f"{split}/{source} only has {added} unused goals of {per_source}")
    return result


def initial_action(physics, goal, noise):
    from scripts.solve import choose_action

    path = MIXED / f"initial/seed{SEED}/checkpoint.pt"
    action, _ = choose_action(environment(physics), model(path), {"goal": goal}, noise, 16, 16)
    return action


def actions(path, obs, anchor, noise, count, *, bounded=True):
    policy = model(path)
    raw = sample(policy, obs, noise, count).astype(float)
    anchor = np.asarray(anchor)
    complete = policy.action_representation == ABSOLUTE_ACTION
    if complete and not bounded:
        return raw
    delta = raw - anchor if complete else raw
    return anchor + (np.clip(delta, -LIMITS, LIMITS) if bounded else delta)


def critic_scores(path, obs, deltas):
    if path not in CRITICS:
        CRITICS[path] = load_critic(path)
    network, scale = CRITICS[path]
    return score(network, scale, obs, deltas)


def feasible_indices(env, proposed):
    indices = []
    for i, action in enumerate(proposed):
        try:
            env.space.plan(action)
        except ValueError:
            continue
        indices.append(i)
    return np.asarray(indices, dtype=int)


def action_trials(env, goal, proposed, *, motion=False):
    return [dict(episode(env, goal, action, "ordinary", record_motion=motion), action=action.tolist())
            for action in proposed]


def hit_interval(left, right):
    delta = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    return paired_interval(delta)
