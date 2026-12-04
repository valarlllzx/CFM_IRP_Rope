from concurrent.futures import ProcessPoolExecutor

import numpy as np

from envs.rope_env import RopeEnv
from envs.trajectory import goal_error


_ENV = None


def _batch(job):
    global _ENV
    if _ENV is None:
        _ENV = RopeEnv()
    actions, goals = job
    output = np.full((len(actions), 3), np.nan)
    for i, (action, goal) in enumerate(zip(actions, goals)):
        if not np.isfinite(action).all():
            output[i, 2] = 0
            continue
        _ENV.reset(goal)
        result = _ENV.execute(action, record_full=False)
        output[i, 2] = result["executed"]
        if result["valid"]:
            output[i, 0] = goal_error(result["tip_trajectory"], goal)[0]
            output[i, 1] = result["tracking_error"]
    return output


def replay(actions, goals, workers):
    if len(actions) != len(goals) or not len(actions):
        raise ValueError("one goal per replay action is required")
    size = 16
    jobs = [(actions[i:i+size], goals[i:i+size]) for i in range(0, len(actions), size)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(_batch, jobs)), axis=0)


def first_seed(seed, goal_id):
    task_seed = int(np.random.SeedSequence([seed, goal_id, 128]).generate_state(1)[0])
    return int(np.random.SeedSequence([task_seed, 0]).generate_state(1)[0])
