"""Single-shot global CFM solver.

Selection is simulation-only: feasible candidates are replayed in a separate
planning environment and ranked by the four-term cost in
``scripts.trajectory_planner``.
"""

import numpy as np
import torch

from envs.trajectory import measure, split_goal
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
    """First-valid selection, kept for random rollouts and as a baseline."""
    if policy is None:
        actions = env.space.sample(np.random.default_rng(seed))[None]
    else:
        actions = policy.propose(observation, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    return (valid[0] if len(valid) else None), {
        "proposals": len(actions), "valid_proposals": len(valid), "selection": "first_valid"}


def _prepare_goal_batch(policy, goal, direction, proposals, seed):
    pos, goal_dir = split_goal(goal)
    if direction is None:
        direction = goal_dir
    goal_dim = getattr(policy.model, "goal_dim", 3)
    if goal_dim == 3:
        return pos, direction, pos
    if direction is not None:
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.shape != (2,):
            raise ValueError(f"4D policy requires 2D (cos, sin) direction, got shape {dir_arr.shape}")
        goal_vec = np.r_[pos, dir_arr].astype(np.float32)
        return pos, dir_arr, goal_vec
    # 3D position-only query on a 4D policy: sample candidate arrival angles across proposals.
    rng = np.random.default_rng(seed)
    angles = np.linspace(-np.pi, np.pi, proposals, endpoint=False) + rng.uniform(-0.05, 0.05, proposals)
    rng.shuffle(angles)
    goals = np.column_stack([
        np.repeat(pos[None], proposals, axis=0),
        np.cos(angles),
        np.sin(angles),
    ]).astype(np.float32)
    return pos, None, goals


def solve_global_cfm(env, goal, policy, *, seed, steps, proposals, threshold,
                     execute=True, planner=None, first_valid=False, direction=None):
    """Roll out feasible proposals in a planning model and execute at most one swing."""
    if sum((planner is not None, first_valid)) > 1:
        raise ValueError("choose one Part 1 planning or baseline mode")
    if planner is not None and planner.env is env:
        raise ValueError("planning must use a separate environment")
    pos, eval_dir, model_goal = _prepare_goal_batch(policy, goal, direction, proposals, seed)
    if model_goal.ndim == 2:
        # Batched multi-angle proposals for a 3D goal query.
        batch = {"goal": torch.as_tensor(model_goal, dtype=torch.float32)}
        with torch.inference_mode():
            sample = policy.model.sample(
                policy.normalizer.encode(batch),
                torch.Generator().manual_seed(seed),
                steps,
            )
        actions = policy.normalizer.decode_action(sample).numpy()
    else:
        actions = policy.propose({"goal": model_goal}, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    selection = "first_valid" if first_valid else "simulation"
    stats = {"proposals": len(actions), "valid_proposals": len(valid), "selection": selection,
             "planning_rollouts": 0, "scored_rollouts": 0}
    if not len(valid):
        return [dict(stats, executed=False, error=None, action=None, reason="no feasible proposal")]
    if first_valid:
        action = valid[0]
    else:
        planner = planner or TrajectoryPlanner.from_env(env)
        action, planning = planner.choose(valid, pos, threshold, eval_dir)
        stats.update(planning)
        if action is None:
            return [dict(stats, executed=False, error=None, action=None, reason="no valid planned rollout")]
    if not execute:
        return [dict(stats, executed=False, error=None, action=action, selected_only=True)]
    env.reset(pos)
    result = env.execute(action, record_full=False)
    if not result["valid"]:
        return [dict(stats, executed=result["executed"], error=None, action=action,
                     reason=result.get("reason"))]
    score = measure(result, pos, threshold, direction=eval_dir)
    return [dict(stats, executed=True, action=action, error=score["distance_m"],
                 angle_error_deg=score["angle_error_deg"], speed_along_m_s=score["speed_along_m_s"],
                 success=score["success"], pos_success=score["pos_success"],
                 error_vector=score["error_vector"], trajectory=result["tip64"])]
