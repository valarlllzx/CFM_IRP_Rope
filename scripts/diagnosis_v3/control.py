"""Compose candidate generation, validation, and value-based selection."""

from pathlib import Path

import numpy as np

from scripts.diagnosis_v3.common import LIMITS, actions, critic_scores, feasible_indices, observation, stable_seed


def actor_moves(config, goal, previous, seed, count):
    obs = observation(goal, previous, "A")
    anchor = np.asarray(previous["action"])
    path = Path(config["path"])
    bounded = config.get("bounded", True)
    if config.get("feedback", "").startswith("quality_"):
        quality = config.get("fixed_quality")
        if quality is None:
            index = int(np.searchsorted(config["quality_bins"], previous["cost"]))
            quality = config["quality_targets"][index]
        counts = [(count + 1) // 2, count // 2]
        return np.concatenate([actions(path, obs | {"quality": [value]}, anchor, stable_seed(seed, i), n,
                                       bounded=bounded)
                               for i, (value, n) in enumerate(zip(quality, counts, strict=True)) if n])
    return actions(path, obs, anchor, seed, count, bounded=bounded)


def gaussian_moves(anchor, seed, count):
    rng = np.random.default_rng(seed)
    return anchor + LIMITS * np.clip(rng.normal(0., .45, (count, len(LIMITS))), -1, 1)


def rank_moves(env, proposed, previous, goal, critic, *, with_scores=False):
    feasible = proposed[feasible_indices(env, proposed)]
    if not len(feasible):
        return (feasible, np.empty(0)) if with_scores else None
    delta = feasible - previous["action"]
    scores, _ = critic_scores(Path(critic), observation(goal, previous, "A"), delta)
    return (feasible, scores) if with_scores else feasible[int(scores.argmax())]


def cem_search(proposed, anchor, rank, noise, *, rounds, batch_size):
    pool, scores = rank(proposed)
    rng = np.random.default_rng(noise)
    for _ in range(rounds):
        if not len(pool):
            break
        elite = (pool[np.argsort(scores)[-4:]] - anchor) / LIMITS
        sampled = np.clip(rng.normal(elite.mean(axis=0), np.maximum(elite.std(axis=0), .08),
                                     (batch_size, len(LIMITS))), -1, 1)
        moves, new_scores = rank(anchor + sampled * LIMITS)
        pool = np.concatenate((pool, moves))
        scores = np.concatenate((scores, new_scores))
    return pool[int(scores.argmax())] if len(pool) else None


def actor_at(config, epoch):
    return {**config, "path": str(Path(config["directory"]) / f"epoch{epoch:03}.pt")}
