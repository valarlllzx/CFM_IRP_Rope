"""Measure cable extension and test a local CMA-ES teacher on validation goals."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

import h5py
import numpy as np
from scipy.spatial import cKDTree

from datasets.build_workspace import RolloutIndex
from envs.config import config
from envs.rope_env import RopeEnv
from envs.trajectory import goal_error
from scripts.diagnosis.common import OUT, THRESHOLD, quantiles, write
from scripts.diagnosis.replay import first_seed


ANGLE_LIMIT = 0.12
TIME_LIMIT = 0.08
DELTA_LIMIT = np.array([ANGLE_LIMIT] * 9 + [TIME_LIMIT] * 3)


def extension():
    settings, env = config("dataset"), config("env")
    length = env["length"]
    with np.load("data/workspace.npz") as file:
        goals = file["goals"]
    with h5py.File("data/raw/test.h5") as file:
        group = file["A"]
        index = RolloutIndex(group, settings, file.attrs["control_dt"])
        tcp = group["tcp_trajectory"][:]
        period = file.attrs["control_dt"]
    delta = index.tip - tcp
    chord = np.linalg.norm(delta, axis=-1)
    horizontal = np.linalg.norm(delta[..., :2], axis=-1)
    speed = np.linalg.norm(np.diff(index.tip, axis=1), axis=2) / period
    speed = np.column_stack((np.zeros(len(speed)), speed))
    reachability = cKDTree(tcp[np.isfinite(tcp).all(axis=-1)])
    nearest_tcp, _ = reachability.query(goals)
    matched = []
    for goal_id, goal in enumerate(goals):
        for action_id in index.neighbors(goal, THRESHOLD):
            n = index.frames[action_id]
            nearest = np.linalg.norm(index.tip[action_id, :n] - goal, axis=-1).argmin()
            matched.append({"goal": goal_id, "action": int(action_id), "frame": int(nearest),
                            "goal_to_tcp_m": float(np.linalg.norm(goal - tcp[action_id, nearest])),
                            "tip_to_tcp_m": float(chord[action_id, nearest]),
                            "horizontal_tip_to_tcp_m": float(horizontal[action_id, nearest]),
                            "tip_speed_m_s": float(speed[action_id, nearest]),
                            "dynamic": bool(index.dynamic[action_id, nearest])})
    dynamic = index.dynamic
    hits = np.array([hit["tip_to_tcp_m"] for hit in matched])
    radial = np.linalg.norm(goals[:, :2], axis=1)
    dynamic_chord = chord[dynamic]
    angle_config = config("action")
    with h5py.File("data/refinement/labels.h5") as file:
        edges = np.concatenate([abs(g["action"][:] - g["previous"][:]) for g in file["train"].values()])
    result = {
        "goals": len(goals), "test_raw_actions": len(index.actions), "rope_length_m": length,
        "goal_base_horizontal_m": quantiles(radial),
        "goal_base_3d_m": quantiles(np.linalg.norm(goals - [0, 0, env["base_height"]], axis=1)),
        "goal_height_m": quantiles(goals[:, 2]),
        "max_sampled_tcp_base_horizontal_m": float(np.nanmax(np.linalg.norm(tcp[..., :2], axis=-1))),
        "goals_beyond_max_tcp_radial": int((radial > np.nanmax(np.linalg.norm(tcp[..., :2], axis=-1))).sum()),
        "goal_nearest_sampled_tcp_m": quantiles(nearest_tcp),
        "dynamic_frames": int(dynamic.sum()),
        "dynamic_chord_m": quantiles(dynamic_chord),
        "dynamic_horizontal_extension_m": quantiles(horizontal[dynamic]),
        "dynamic_extended_fraction": float(np.mean(dynamic_chord >= 0.95 * length)),
        "dynamic_horizontal_80pct_fraction": float(np.mean(horizontal[dynamic] >= 0.80 * length)),
        "actions_ever_dynamic_extended": int(np.any(dynamic & (chord >= 0.95 * length), axis=1).sum()),
        "actions_ever_dynamic_horizontal_80pct": int(np.any(dynamic & (horizontal >= 0.80 * length), axis=1).sum()),
        "matched_hits": len(matched),
        "hit_dynamic_fraction": float(np.mean([r["dynamic"] for r in matched])),
        "hit_extended_fraction": float(np.mean(hits >= 0.95 * length)),
        "hit_chord_m": quantiles(hits),
        "hit_goal_to_tcp_m": quantiles([r["goal_to_tcp_m"] for r in matched]),
        "hit_horizontal_extension_m": quantiles([r["horizontal_tip_to_tcp_m"] for r in matched]),
        "hit_horizontal_80pct_fraction": float(np.mean([r["horizontal_tip_to_tcp_m"] >= 0.80 * length for r in matched])),
        "hit_tip_speed_m_s": quantiles([r["tip_speed_m_s"] for r in matched]),
        "linked_angle_max_rad": quantiles(edges[:, :9].max(axis=1)),
        "linked_duration_max_s": quantiles(edges[:, 9:].max(axis=1)),
        "linked_edges_within_pilot_limits": float(np.mean(np.all(edges <= DELTA_LIMIT, axis=1))),
        "joint_velocity_limits": angle_config["velocity"],
        "per_hit": matched,
    }
    sweep = OUT / "physics_raw.npz"
    if sweep.is_file():
        with np.load(sweep) as physics:
            rows = physics["action_ids"]
            hit_frames = [np.linalg.norm(index.tip[i, :index.frames[i]] - goal, axis=-1).argmin()
                          for i, goal in zip(rows, physics["own_goals"])]
            at_hit = horizontal[rows, hit_frames]
            order = np.argsort(at_hit)
            quarters = {"lower_quarter": order[:len(rows) // 4], "upper_quarter": order[-(len(rows) // 4):]}
            result["matched_physics_strata"] = {}
            for name, ids in quarters.items():
                result["matched_physics_strata"][name] = {
                    "horizontal_extension_m": quantiles(at_hit[ids]), "physics": {}}
                for variant in ("B", "C", "D", "E", "tip_g_2"):
                    delta_path = physics[f"{variant}_paths"][ids] - physics["A_paths"][ids]
                    path_rms = np.sqrt(np.mean(np.sum(delta_path**2, axis=2), axis=1))
                    delta_error = abs(physics[f"{variant}_own_errors"][ids] - physics["A_own_errors"][ids])
                    result["matched_physics_strata"][name]["physics"][variant] = {
                        "path_rms_m": quantiles(path_rms), "absolute_goal_error_change_m": quantiles(delta_error)}
    write("continuity_geometry", result)
    print("Geometry and existing refinement edges measured.", flush=True)


def initial_failures():
    import torch

    from models.policy import load_policy
    from scripts.solve import choose_action

    torch.set_num_threads(1)
    policy = load_policy(Path("runs/seed17/initial/checkpoint.pt"))
    env = RopeEnv()
    with np.load("data/workspace_val.npz") as file:
        goals = file["goals"]
    radial = np.linalg.norm(goals[:, :2], axis=1)
    groups = (("near", radial <= np.median(radial)), ("far", radial > np.median(radial)))
    rng = np.random.default_rng(937)
    selected = []
    for group, mask in groups:
        choices = []
        for goal_id in rng.permutation(np.flatnonzero(mask)):
            goal = goals[goal_id]
            action, _ = choose_action(env, policy, {"goal": goal}, first_seed(17, int(goal_id)), 16, 16)
            if action is None:
                continue
            env.reset(goal)
            result = env.execute(action, record_full=False)
            if result["valid"] and 0.045 <= goal_error(result["tip_trajectory"], goal)[0] <= 0.16:
                choices.append((group, int(goal_id), goal, action))
            if len(choices) == 3:
                break
        if len(choices) != 3:
            raise ValueError(f"not enough validation misses in the {group} stratum")
        selected.extend(choices)
    return selected


def cma_chain(job):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Could not import matplotlib.pyplot")
        from cma import CMAEvolutionStrategy

    group, goal_id, goal, starting = job
    env = RopeEnv()

    def episode(action):
        env.reset(goal)
        result = env.execute(action, record_full=False)
        if not result["valid"]:
            return None, int(result["executed"])
        error, offset = goal_error(result["tip_trajectory"], goal)
        return {"action": action.tolist(), "error_m": error, "error_vector_m": offset.tolist(),
                "tip64_m": result["tip64"].tolist()}, 1

    anchor, initial_executed = episode(starting)
    assert initial_executed and anchor is not None and anchor["error_m"] > THRESHOLD
    chain = [anchor]
    search_history = []
    physical_calls = proposed = rejected = numerical = 0
    for stage in range(6):
        center = np.array(anchor["action"])
        strategy = CMAEvolutionStrategy(np.zeros(12), 0.45, {
            "bounds": [-1, 1], "popsize": 12, "seed": 81 + goal_id * 10 + stage,
            "verbose": -9, "verb_log": 0,
        })
        improved = None
        for generation in range(4):
            candidates = strategy.ask()
            costs = []
            best = None
            for candidate in candidates:
                proposed += 1
                candidate = np.clip(candidate, -1, 1)
                trial, executed = episode(center + DELTA_LIMIT * candidate)
                physical_calls += executed
                rejected += not executed
                numerical += trial is None and bool(executed)
                if trial is None:
                    costs.append(2.0 + 0.001 * np.linalg.norm(candidate))
                    continue
                cost = trial["error_m"] + 0.001 * np.sqrt(np.mean(candidate**2))
                costs.append(cost)
                if best is None or trial["error_m"] < best["error_m"]:
                    best = trial
            strategy.tell(candidates, costs)
            search_history.append({"stage": stage, "generation": generation,
                                   "best_error_m": None if best is None else best["error_m"]})
            if best is not None and (best["error_m"] <= THRESHOLD or best["error_m"] <= anchor["error_m"] - 0.001):
                improved = best
                break
        if improved is None:
            break
        chain.append(improved)
        anchor = improved
        if anchor["error_m"] <= THRESHOLD:
            break
    for old, new in zip(chain[:-1], chain[1:]):
        gap = np.abs(np.array(new["action"]) - old["action"])
        assert np.all(gap <= DELTA_LIMIT + 1e-10) and new["error_m"] < old["error_m"]
    return {"stratum": group, "goal_id": goal_id, "goal_m": goal.tolist(),
            "goal_radius_m": float(np.linalg.norm(goal[:2])),
            "chain": chain, "candidate_search": search_history, "proposals": proposed,
            "physical_calls_excluding_start": physical_calls, "kinematic_rejections": rejected,
            "numerical_failures": numerical}


def pilot(workers):
    jobs = initial_failures()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for row in pool.map(cma_chain, jobs):
            results.append(row)
            print(row["stratum"], row["goal_id"],
                  [round(item["error_m"] * 100, 2) for item in row["chain"]],
                  row["physical_calls_excluding_start"], flush=True)
    write("continuity_cma_pilot", {"source": "validation", "physics": "A",
                                   "angle_limit_rad": ANGLE_LIMIT, "duration_limit_s": TIME_LIMIT,
                                   "cases": results})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("geometry", "pilot"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "geometry":
        extension()
    else:
        pilot(args.workers)


if __name__ == "__main__":
    main()
