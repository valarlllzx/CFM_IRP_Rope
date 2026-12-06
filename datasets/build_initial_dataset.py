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
   than the hit threshold) and enforce a minimum action separation so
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
from datasets.trace_quality import execute_trace, quality
from envs.config import DATA_DIR, config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import lift_action, measure


def scales_for(name):
    train = config("dataset")["train_physics"]
    return RopeScales(*train[name]) if name in train else RopeScales()


def trajectory_cost(result, goal, margin, settings):
    """d_min plus smoothness and clearance penalties (metres)."""
    score = measure(result, goal, settings["threshold"])
    distance = score["distance_m"]
    # Smoothness proxy: max finite-difference speed along the recorded tip.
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
    home = config("env")["home"]
    margin = settings["label_margin"]
    rng = np.random.default_rng(seed)
    accepted, executions, archive_rows = [], 0, []
    center = np.asarray(goal, dtype=float)
    for start in range(settings["starts_per_goal"]):
        # --- warm start: nearest library actions become the initial population
        # Perturb the query point slightly per start so the warm-start set
        # differs, otherwise every start would replay the same neighbours.
        warm = center + rng.normal(0.0, 0.015 + 0.01 * start, 3)
        candidates = _library_actions(name, warm, settings)
        if not len(candidates):
            continue
        candidates = [lift_action(c, active_joints, home) for c in candidates]
        population = [c for c in candidates if _plans(env, c)]
        if not population:
            continue
        population = np.asarray(population, dtype=float)
        mean = population.mean(axis=0)
        std = 0.35 * span
        best, best_cost = None, np.inf

        def evaluate(action):
            """Archive valid swings and admit quality-qualified actions to CEM."""
            if not _plans(env, action):
                return None
            result = execute_trace(env, action, goal)
            nonlocal executions
            executions += result["executed"]
            if not result["valid"]:
                return None
            metrics, reason = quality(result, env.space, settings)
            archive_rows.append((goal, action, result["tip64"], metrics))
            if reason:
                return None
            return trajectory_cost(result, goal, margin, settings)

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
        # the best library actions within the hit threshold, flagged by
        # using the looser bound. High-margin labels always take precedence.
        for action in _library_actions(name, center, settings):
            action = lift_action(action, active_joints, home)
            if not _plans(env, action):
                continue
            result = execute_trace(env, action, goal)
            executions += result["executed"]
            if not result["valid"]:
                continue
            metrics, reason = quality(result, env.space, settings)
            archive_rows.append((goal, action, result["tip64"], metrics))
            _, distance = trajectory_cost(result, goal, margin, settings)
            if not reason and distance <= settings["threshold"]:
                accepted.append(np.asarray(action, dtype=float))
    return name, goal, accepted, executions, archive_rows


_LIBRARY = {}


def _library_actions(name, goal, settings):
    """Nearest existing library actions for a goal (warm start)."""
    if name not in _LIBRARY:
        with h5py.File(DATA_DIR / "raw/train.h5") as file:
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
    with np.load(DATA_DIR / "workspace_val.npz") as workspace:
        return workspace["goals"][:count]


def _train_region_goals(count, seed):
    """Distinct goals inside the training spatial region, from train.h5."""
    settings = config("dataset")
    rng = np.random.default_rng(seed)
    picked = []
    with h5py.File(DATA_DIR / "raw/train.h5") as file:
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


def build(out, splits, per_split, workers, active_joints, physics=None, archive_out=None, overrides=None):
    """Mine labels and, in the same pass, archive every executed swing for TRACE relabelling."""
    settings = config("dataset") | config("train")["label_mining"] | (overrides or {})
    temporary = out.with_suffix(".partial.h5")
    archive_temporary = archive_out.with_suffix(".partial.h5") if archive_out else None
    counts = Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    if archive_out:
        archive_out.parent.mkdir(parents=True, exist_ok=True)
    archive_file = h5py.File(archive_temporary, "w") if archive_out else None
    try:
        with h5py.File(temporary, "w") as target:
            target.attrs.update({key: value for key, value in settings.items()
                                 if isinstance(value, (int, float, str, bool))})
            target.attrs["active_joints"] = active_joints
            for split, count in zip(splits, per_split):
                goals = goals_for(split, count, settings["seed"])
                names = physics or config("dataset")["train_physics"]
                jobs = [(name, goal, settings["seed"] + 17 * i, settings, active_joints)
                        for name in names for i, goal in enumerate(goals)]
                fold = target.create_group(split)
                buckets = {name: ([], [], []) for name in names}
                rows = {name: ([], [], [], []) for name in names}
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    for name, goal, accepted, executions, archive_rows in pool.map(mine, jobs, chunksize=1):
                        for action in accepted:
                            buckets[name][0].append(goal)
                            buckets[name][1].append(action)
                            buckets[name][2].append(executions)
                        counts[split] += len(accepted)
                        for row_goal, row_action, row_tip, metrics in archive_rows:
                            rows[name][0].append(row_goal)
                            rows[name][1].append(row_action)
                            rows[name][2].append(row_tip)
                            rows[name][3].append(metrics)
                for name, (goals_out, actions_out, _) in buckets.items():
                    group = fold.create_group(name)
                    group.create_dataset("goal", data=np.asarray(goals_out, dtype=np.float32).reshape(-1, 3),
                                         compression="lzf")
                    group.create_dataset("action", data=np.asarray(actions_out, dtype=np.float32).reshape(
                        -1, 3 * (active_joints + 1)), compression="lzf")
                if archive_file is not None:
                    archive_fold = archive_file.create_group(split)
                    for name, (goal_rows, action_rows, tip_rows, metrics) in rows.items():
                        group = archive_fold.create_group(name)
                        group.create_dataset("goal", data=np.asarray(goal_rows, dtype=np.float32).reshape(-1, 3),
                                             compression="lzf")
                        group.create_dataset("action", data=np.asarray(action_rows, dtype=np.float32).reshape(
                            -1, 3 * (active_joints + 1)), compression="lzf")
                        group.create_dataset("tip64", data=np.asarray(tip_rows, dtype=np.float32).reshape(-1, 64, 3),
                                             compression="lzf")
                        for key in ("curvature_m_inv", "joint_margin", "peak_speed_m_s", "collision"):
                            values = [row[key] for row in metrics]
                            array = (np.asarray(values, dtype=bool).reshape(-1, 3) if key == "collision"
                                     else np.asarray(values, dtype=np.float32))
                            group.create_dataset(key, data=array, compression="lzf")
                print(f"mined {split}: {sum(len(v[1]) for v in buckets.values())} labels, "
                      f"{sum(len(v[0]) for v in rows.values())} archived swings", flush=True)
        temporary.replace(out)
        if archive_file is not None:
            archive_file.close()
            archive_file = None
            archive_temporary.replace(archive_out)
        print(f"wrote {out}: {dict(counts)}", flush=True)
    finally:
        if archive_file is not None:
            archive_file.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA_DIR / "initial/mined.h5")
    parser.add_argument("--splits", nargs="+", choices=("train", "val"), default=["train", "val"])
    parser.add_argument("--goals", type=int, nargs="+", default=[60, 15],
                        help="goal count per split (same order as --splits)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--active-joints", type=int, choices=(3, 5),
                        default=config("train").get("active_joints", 3))
    parser.add_argument("--physics", nargs="+", help="configuration groups (default: all training physics)")
    parser.add_argument("--archive-out", type=Path,
                        help="also archive every executed swing (goal/action/tip64/quality) for TRACE relabelling")
    parser.add_argument("--starts-per-goal", type=int,
                        help="override label_mining.starts_per_goal (more starts = more labels per goal)")
    parser.add_argument("--label-margin", type=float, help="override label_mining.label_margin (metres)")
    args = parser.parse_args()
    if len(args.goals) != len(args.splits):
        parser.error("--goals must have one entry per --splits value")
    overrides = {}
    if args.starts_per_goal is not None:
        overrides["starts_per_goal"] = args.starts_per_goal
    if args.label_margin is not None:
        overrides["label_margin"] = args.label_margin
    build(args.out, args.splits, args.goals, args.workers, args.active_joints, args.physics,
          args.archive_out, overrides)


if __name__ == "__main__":
    main()
