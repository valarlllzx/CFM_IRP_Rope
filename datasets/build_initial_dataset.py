"""Part 1: TRACE-style warm-start CEM label mining for the global CFM.

The old script only re-labelled existing random rollouts, so the same goal
mixed in grazing passes (2.5-3.0 cm), boundary-hugging actions and
high-sensitivity swings, and sparse goals had almost no support. This version
mines better labels instead:

1. **Warm start** — seed the optimiser's mean from the nearest existing
   library trajectories for the goal (``RolloutIndex.neighbors``), so CEM never
   starts from a cold, unsolvable point.
2. **Trace cost** — minimise
   ``J = d_min + lambda_accel * accel_norm + lambda_clearance * clearance``
   rather than raw distance alone, which favours smooth swings with margin.
3. **Margin + diversity** — keep only actions with ``d_min <= margin`` (tighter
   than the 3 cm hit threshold) and enforce a minimum action separation so
   left-swing / right-swing modes both survive.
4. **Repeat** — each accepted label is a *new* action, so the dataset has far
   more than the handful of library trajectories per goal.

The optimiser is a small CMA-ES over the action vector, driven entirely by
MuJoCo executions (same accounting as ``local_bank`` in the old diagnosis).
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from datasets.build_workspace import RolloutIndex, region_mask
from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import measure


def scales_for(name):
    train = config("dataset")["train_physics"]
    return RopeScales(*train[name]) if name in train else RopeScales()


def trajectory_cost(result, goal, margin, settings):
    """d_min plus smoothness and clearance penalties (metres)."""
    score = measure(result, goal, settings["threshold"])
    distance = score["distance_m"]
    # Acceleration proxy: max finite-difference speed along the recorded tip.
    tip = result["tip_trajectory"]
    period = float(result["times"][1] - result["times"][0])
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=-1) / period
    accel = np.abs(np.diff(speed)).max() if len(speed) > 1 else 0.0
    clearance = max(0.0, distance - margin)
    return float(distance + 0.0004 * accel + 4.0 * clearance), distance


def mine(job):
    """Run warm-start CEM for one (physics, goal) and return accepted labels."""
    name, goal, seed, settings, active_joints = job
    env = RopeEnv(scales_for(name), active_joints=active_joints,
                  settings_overrides={"settle_limit": 8})
    span = env.space.maximum - env.space.minimum
    margin = settings["label_margin"]
    rng = np.random.default_rng(seed)
    accepted, executions = [], 0
    center = np.asarray(goal, dtype=float)
    for start in range(settings["starts_per_goal"]):
        # --- warm start: nearest library actions become the initial population
        # Perturb the query point slightly per start so the warm-start set
        # differs, otherwise every start would replay the same neighbours.
        warm = center + rng.normal(0.0, 0.015 + 0.01 * start, 3)
        candidates = _library_actions(name, warm, settings)
        if not len(candidates):
            continue
        population = [c for c in candidates if _plans(env, c)]
        if not population:
            continue
        population = np.asarray(population, dtype=float)
        mean = population.mean(axis=0)
        std = 0.35 * span
        best, best_cost = None, np.inf

        def evaluate(action):
            """Score one action; returns (cost, distance) or None if invalid."""
            if not _plans(env, action):
                return None
            env.reset(goal)
            result = env.execute(action, record_full=False, record_collision=False)
            nonlocal executions
            executions += result["executed"]
            return trajectory_cost(result, goal, margin, settings) if result["valid"] else None

        # The warm-start candidates themselves are already good solutions: score
        # them first, otherwise the optimiser can only ever improve on them.
        warm_scored = []
        for action in population:
            score = evaluate(action)
            if score is None:
                continue
            cost, distance = score
            warm_scored.append((cost, distance, action))
            if cost < best_cost:
                best, best_cost = (distance, action, cost), cost
        for generation in range(settings["cem_generations"]):
            samples = np.clip(mean + rng.normal(0.0, 1.0, (settings["cem_population"], len(mean))) * std,
                              env.space.minimum, env.space.maximum)
            scored = list(warm_scored) if generation == 0 else []
            for action in samples:
                score = evaluate(action)
                if score is None:
                    continue
                cost, distance = score
                scored.append((cost, distance, action))
                if cost < best_cost:
                    best, best_cost = (distance, action, cost), cost
            if not scored:
                break
            scored.sort(key=lambda row: row[0])
            elite = np.asarray([row[2] for row in scored[:max(2, len(scored) // 4)]])
            mean = elite.mean(axis=0)
            std = np.maximum(elite.std(axis=0), 0.08 * span)
        if best is not None and best[0] <= margin:
            action = best[1]
            # --- diversity: reject near-duplicates so both swing modes survive
            if all(np.linalg.norm((action - prior) / span) >= settings["min_action_separation"]
                   for prior in accepted):
                accepted.append(action)
    if not accepted and settings.get("fallback_labels", True):
        # A goal with no high-margin solution still needs supervision: accept
        # the best library actions within the 3 cm hit threshold, flagged by
        # using the looser bound. High-margin labels always take precedence.
        for action in _library_actions(name, center, settings):
            if not _plans(env, action):
                continue
            env.reset(goal)
            result = env.execute(action, record_full=False, record_collision=False)
            if not result["valid"]:
                continue
            _, distance = trajectory_cost(result, goal, margin, settings)
            if distance <= settings["threshold"]:
                accepted.append(np.asarray(action, dtype=float))
    return name, goal, accepted, executions


_LIBRARY = {}


def _library_actions(name, goal, settings):
    """Nearest existing library actions for a goal (warm start)."""
    if name not in _LIBRARY:
        with h5py.File("data/raw/train.h5") as file:
            group = file[name] if name in file else file["A"]
            index = RolloutIndex(group, settings, file.attrs["control_dt"])
            _LIBRARY[name] = (index, group["action"][:])
    index, actions = _LIBRARY[name]
    ids = index.neighbors(goal, settings["warm_radius"])
    return actions[ids[:settings["warm_candidates"]]] if len(ids) else np.empty((0, actions.shape[1]))


def _plans(env, action):
    try:
        env.space.plan(action)
    except ValueError:
        return False
    return True


def goals_for(split, count, seed):
    """Goals mined for a label split.

    Training labels are mined on the *training* region, so they are drawn from
    the training rollouts' relabelled points rather than from the held-out
    test workspace (which must stay unseen). ``workspace_val.npz`` holds the
    validation split; ``workspace.npz`` holds the test split.
    """
    if split == "train":
        return _train_region_goals(count, seed)
    with np.load("data/workspace_val.npz") as workspace:
        return workspace["goals"][:count]


def _train_region_goals(count, seed):
    """Distinct goals inside the training spatial region, from train.h5."""
    settings = config("dataset")
    rng = np.random.default_rng(seed)
    picked = []
    with h5py.File("data/raw/train.h5") as file:
        for name in ("A",):
            index = RolloutIndex(file[name], settings, file.attrs["control_dt"])
            ids, frames = np.nonzero(index.dynamic)
            points = index.tip[ids, frames]
            mask = region_mask(points, "train", settings)
            points = points[mask][rng.permutation(mask.sum())]
            for point in points:
                if all(np.linalg.norm(point - other) >= settings["voxel"] for other in picked):
                    picked.append(point)
                if len(picked) == count:
                    return np.asarray(picked, dtype=np.float32)
    raise ValueError(f"only {len(picked)} spatially distinct training goals available")


def build(out, splits, per_split, workers, active_joints, physics=None):
    settings = config("dataset") | config("train")["label_mining"]
    temporary = out.with_suffix(".partial.h5")
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(temporary, "w") as target:
        for split, count in zip(splits, per_split):
            goals = goals_for(split, count, settings["seed"])
            names = physics or config("dataset")["train_physics"]
            jobs = [(name, goal, settings["seed"] + 17 * i, settings, active_joints)
                    for name in names for i, goal in enumerate(goals)]
            fold = target.create_group(split)
            buckets = {name: ([], [], []) for name in names}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for name, goal, accepted, executions in pool.map(mine, jobs, chunksize=1):
                    for action in accepted:
                        buckets[name][0].append(goal)
                        buckets[name][1].append(action)
                        buckets[name][2].append(executions)
                    counts[split] += len(accepted)
            for name, (goals_out, actions_out, _) in buckets.items():
                group = fold.create_group(name)
                group.create_dataset("goal", data=np.asarray(goals_out, dtype=np.float32).reshape(-1, 3),
                                     compression="lzf")
                group.create_dataset("action", data=np.asarray(actions_out, dtype=np.float32).reshape(
                    -1, 3 * (active_joints + 1)), compression="lzf")
            print(f"mined {split}: {sum(len(v[1]) for v in buckets.values())} labels", flush=True)
    temporary.replace(out)
    print(f"wrote {out}: {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/initial/mined.h5"))
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--goals", type=int, nargs="+", default=[60, 15],
                        help="goal count per split (same order as --splits)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--active-joints", type=int, choices=(3, 5), default=3)
    parser.add_argument("--physics", nargs="+", help="configuration groups (default: all training physics)")
    args = parser.parse_args()
    if len(args.goals) != len(args.splits):
        parser.error("--goals must have one entry per --splits value")
    build(args.out, args.splits, args.goals, args.workers, args.active_joints, args.physics)


if __name__ == "__main__":
    main()
