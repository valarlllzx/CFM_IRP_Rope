"""Two decoupled solvers: single-shot global CFM (Part 1) and 3-D IRP (Part 2)."""

import numpy as np
import torch

from envs.trajectory import measure
from scripts.trajectory_planner import TrajectoryPlanner


def plans(env, action):
    try:
        env.space.plan(action)
    except ValueError:
        return False
    return True


def feasible(env, actions):
    actions = np.asarray(actions, dtype=float)
    keep = [action for action in actions if plans(env, action)]
    return np.asarray(keep, dtype=float).reshape(-1, actions.shape[-1])


def choose_action(env, policy, observation, seed, steps, proposals):
    """First-valid selection, kept for random rollouts and as a Part 1 baseline."""
    if policy is None:
        actions = env.space.sample(np.random.default_rng(seed))[None]
    else:
        actions = policy.propose(observation, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    return (valid[0] if len(valid) else None), {
        "proposals": len(actions), "valid_proposals": len(valid), "selection": "first_valid"}


def solve_global_cfm(env, goal, policy, *, seed, steps, proposals, threshold, proxy=None, reset_tip=None,
                     execute=True, planner=None, first_valid=False):
    """Roll out feasible proposals in a planning model and execute at most one swing."""
    if sum((proxy is not None, planner is not None, first_valid)) > 1:
        raise ValueError("choose one Part 1 planning or baseline mode")
    if planner is not None and planner.env is env:
        raise ValueError("planning must use a separate environment")
    actions = policy.propose({"goal": goal}, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    selection = "proxy" if proxy is not None else "first_valid" if first_valid else "simulation"
    stats = {"proposals": len(actions), "valid_proposals": len(valid), "selection": selection,
             "planning_rollouts": 0, "scored_rollouts": 0}
    if not len(valid):
        return [dict(stats, executed=False, error=None, action=None, reason="no feasible proposal")]
    if first_valid:
        action = valid[0]
    elif proxy is not None:
        costs = proxy.cost(valid, goal, anchor_tip=np.asarray(reset_tip)[None])
        index = int(costs.argmin())
        action = valid[index]
        stats[getattr(proxy, "score_name", "predicted_cost_m")] = float(costs[index])
    else:
        planner = planner or TrajectoryPlanner.from_env(env)
        action, planning = planner.choose(valid, goal, threshold)
        stats.update(planning)
        if action is None:
            return [dict(stats, executed=False, error=None, action=None, reason="no valid planned rollout")]
    if not execute:
        return [dict(stats, executed=False, error=None, action=action, selected_only=True)]
    env.reset(goal)
    result = env.execute(action, record_full=False)
    if not result["valid"]:
        return [dict(stats, executed=result["executed"], error=None, action=action,
                     reason=result.get("reason"))]
    score = measure(result, goal, threshold)
    return [dict(stats, executed=True, action=action, error=score["distance_m"],
                 success=score["success"], error_vector=score["error_vector"],
                 trajectory=result["tip64"])]


def solve_irp_3d(env, goal, dynamics, *, initial_action, trials, seed, threshold, config):
    """Part 2: adaptive multi-scale sampling, delta-dynamics ranking, best-so-far.

    ``initial_action`` is a plain action array, so Part 2 never depends on
    Part 1: a library nearest neighbour, a random sample or a CFM checkpoint
    are all equally valid starting points.
    """
    history = []
    best = None
    for trial in range(trials):
        if trial == 0:
            action = np.asarray(initial_action, dtype=float)
        elif best is None:
            history.append({"executed": False, "error": None, "action": None, "reason": "no measured anchor"})
            continue
        else:
            action = _irp_move(env, dynamics, best, goal, seed, trial, config)
        if action is None:
            history.append({"executed": False, "error": None, "action": None})
            continue
        env.reset(goal)
        result = env.execute(action, record_full=False, record_tcp=True)
        if not result["valid"]:
            history.append({"executed": result["executed"], "error": None, "action": action})
            continue
        score = measure(result, goal, threshold)
        row = {"executed": True, "action": action, "error": score["distance_m"],
               "success": score["success"], "error_vector": score["error_vector"],
               "trajectory": result["tip64"], "tip64": result["tip64"]}
        history.append(row)
        if score["success"]:
            break
        # Best-so-far anchor: a worse trial never becomes the next anchor.
        if best is None or row["error"] < best["error"]:
            best = row
    return history


def _irp_move(env, dynamics, best, goal, seed, trial, config):
    limits = dynamics.limits
    proposals = config.get("proposals", 16)
    fine = best["error"] < config.get("fine_threshold_m", 0.08)
    scale = config.get("fine_scale", 0.3) if fine else 1.0
    rng = np.random.default_rng(int(np.random.SeedSequence([seed, trial, 7]).generate_state(1)[0]))
    anchor = np.asarray(best["action"], dtype=float)
    start = anchor + limits * scale * np.clip(rng.normal(0.0, 0.45, (proposals, len(limits))), -1, 1)

    def rank(moves):
        valid = feasible(env, moves)
        if not len(valid):
            return valid, np.empty(0)
        return valid, -dynamics.cost(valid, goal, anchor, best["tip64"])

    pool, scores = rank(start)
    for _ in range(config.get("cem_rounds", 2)):
        if not len(pool):
            break
        elite = (pool[np.argsort(scores)[-4:]] - anchor) / limits
        sampled = np.clip(rng.normal(elite.mean(axis=0), np.maximum(elite.std(axis=0), 0.08),
                                     (config.get("cem_batch", 64), len(limits))), -1, 1)
        moves, extra = rank(anchor + sampled * limits)
        pool, scores = np.concatenate((pool, moves)), np.concatenate((scores, extra))
    if not len(pool):
        return None
    chosen = pool[int(scores.argmax())]
    return None if np.any(np.abs(chosen - anchor) > limits + 1e-8) else chosen
