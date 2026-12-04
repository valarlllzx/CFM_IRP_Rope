from time import perf_counter

import numpy as np
import torch

from envs.trajectory import goal_error


def choose_action(env, policy, observation, seed, steps, proposals):
    start = perf_counter()
    if policy is None:
        actions = env.space.sample(np.random.default_rng(seed))[None]
    else:
        generator = torch.Generator().manual_seed(seed)
        actions = policy.propose(observation, generator, steps, 1 if policy.kind == "mlp" else proposals)
    generation = perf_counter() - start
    valid = []
    for action in actions:
        try:
            env.space.plan(action)
        except ValueError:
            continue
        valid.append(action)
    return (valid[0] if valid else None), {
        "proposals": len(actions), "valid_proposals": len(valid),
        "generation_seconds": generation, "selection_seconds": perf_counter() - start,
    }


def solve(env, goal, initial, refine=None, *, trials, seed, steps, proposals, threshold,
          shuffle=None, cache=None):
    history = []
    previous = None
    previous_trial = None
    for trial in range(trials):
        policy = refine if previous is not None and refine is not None else initial
        observation = {"goal": goal}
        if previous is not None:
            observation.update(previous=previous["action"],
                               trajectory=previous["trajectory"] if shuffle is None else
                               shuffle.get(previous_trial, previous["trajectory"]),
                               error=previous["error_vector"])
        action_seed = int(np.random.SeedSequence([seed, trial]).generate_state(1)[0])
        action, stats = choose_action(env, policy, observation, action_seed, steps, proposals)
        if action is None:
            history.append(dict(stats, executed=False, error=None))
            continue
        key = action.tobytes()
        if cache is not None and key in cache:
            result = cache[key]
        else:
            env.reset(goal)
            result = env.execute(action, record_full=False)
            keep = ("valid", "executed", "reason", "tip_trajectory", "tip64", "collision", "tracking_error")
            result = {k: result[k] for k in keep if k in result}
            if cache is not None:
                cache[key] = result
        if not result["valid"]:
            history.append(dict(stats, executed=result["executed"], error=None,
                                action=action, reason=result.get("reason")))
            continue
        error, vector = goal_error(result["tip_trajectory"], goal)
        previous = dict(stats, executed=True, action=action, error=error,
                        error_vector=vector, trajectory=result["tip64"],
                        collision=np.asarray(result["collision"]).tolist(),
                        tracking_error=result["tracking_error"])
        previous_trial = trial
        history.append(previous)
        if error <= threshold:
            break
    return history
