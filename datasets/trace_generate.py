"""Algorithm 1 TRACE data generation (Point It, Strike It Sec. IV-B1).

Starts from a verified reference whip swing (g_ref, w_ref), expands across
4D workspace cone targets (position + arrival angle) by warm-starting CEM from
the stored swing whose tip path passes closest to each target, refines solved
targets in spanning-tree order, and emits hindsight-labeled M <= 1 pairs into
``dense_trace.h5``.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import h5py
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import cKDTree

from datasets.build_workspace import build_cone_goals, cells, region_mask
from datasets.trace_quality import execute_trace, quality
from envs.config import DATA_DIR, config
from envs.rope_env import RopeEnv
from envs.trajectory import (
    project_arrival,
    resample,
    sample_workspace_goals,
    workspace_cone_mask,
)
from scripts.trajectory_planner import TrajectoryPlanner


REFERENCE_SWINGS = np.asarray(config("action")["whip_seeds"], dtype=float)

_ENV = None
_PLANNER = None
_DS_CFG = None
_TR_CFG = None


def _init_worker():
    global _ENV, _PLANNER, _DS_CFG, _TR_CFG
    _DS_CFG = config("dataset")
    _TR_CFG = config("train")
    _ENV = RopeEnv(active_joints=_TR_CFG.get("active_joints", 5),
                   settings_overrides={"settle_limit": 8.0})
    _PLANNER = TrajectoryPlanner(_ENV, _TR_CFG["initial_cfm"]["planning"])


def _sample_seed_job(seed):
    w_rand = _ENV.space.sample(np.random.default_rng(seed))
    res = execute_trace(_ENV, w_rand, collision_substeps=False)
    if not res["valid"]:
        return None
    packed = _pack_trace(w_rand, res, np.zeros(5, dtype=np.float32))
    if packed["quality_reason"] is None and packed["curvature_m_inv"] <= 10.0:
        return packed
    return None


def _cem_solve_job(job):
    """Run warm-started CEM from ``w0`` toward 4D goal ``goal_4d``."""
    target_idx, goal_4d, w0, seed, cem_pop, cem_gens, elite_frac, warm_scale = job
    rng = np.random.default_rng(seed)
    span = _ENV.space.maximum - _ENV.space.minimum
    threshold = _DS_CFG["threshold"]
    mean = np.clip(np.asarray(w0, dtype=float), _ENV.space.minimum, _ENV.space.maximum)
    std = warm_scale * span

    best = None  # (cost, accepted, action, result, score)

    def eval_action(act):
        nonlocal best
        try:
            sp = _ENV.space.plan(act)
            act = np.r_[act[:-1], float(sp.x[-1])]
        except ValueError:
            return None
        res = execute_trace(_ENV, act, goal_4d, collision_substeps=False)
        if not res["valid"]:
            return None
        score = _PLANNER.cost(res, goal_4d, threshold)
        if not np.isfinite(score["cost"]):
            return None
        row = (score["cost"], score["accepted"], act, res, score)
        if best is None or (row[1] and not best[1]) or (row[1] == best[1] and row[0] < best[0]):
            best = row
        return row

    scored0 = eval_action(mean)
    if best is not None and best[1]:
        verified = execute_trace(_ENV, best[2], goal_4d)
        vscore = _PLANNER.cost(verified, goal_4d, threshold)
        return target_idx, goal_4d, best[2], vscore["cost"], vscore["accepted"], _pack_trace(best[2], verified, goal_4d)

    for gen in range(cem_gens):
        candidates = np.clip(
            mean + rng.normal(0.0, 1.0, (cem_pop, len(mean))) * std,
            _ENV.space.minimum, _ENV.space.maximum,
        )
        scored = [scored0] if (gen == 0 and scored0 is not None) else []
        for cand in candidates:
            item = eval_action(cand)
            if item is not None:
                scored.append(item)
        if not scored:
            break
        scored.sort(key=lambda x: (not x[1], x[0]))
        n_elite = max(2, int(np.ceil(elite_frac * len(scored))))
        elites = np.asarray([row[2] for row in scored[:n_elite]])
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 0.03 * span)
        if best is not None and best[1]:
            break

    if best is None:
        return target_idx, goal_4d, None, np.inf, False, None
    verified = execute_trace(_ENV, best[2], goal_4d)
    vscore = _PLANNER.cost(verified, goal_4d, threshold)
    return target_idx, goal_4d, best[2], vscore["cost"], vscore["accepted"], _pack_trace(best[2], verified, goal_4d)


def _eval_candidate_job(job):
    """Evaluate a neighbor action on target ``goal_4d`` for spanning-tree refinement."""
    target_idx, goal_4d, action = job
    try:
        sp = _ENV.space.plan(action)
        action = np.r_[action[:-1], float(sp.x[-1])]
    except ValueError:
        return target_idx, None, np.inf, False, None
    res = execute_trace(_ENV, action, goal_4d)
    if not res["valid"]:
        return target_idx, None, np.inf, False, None
    score = _PLANNER.cost(res, goal_4d, _DS_CFG["threshold"])
    if not np.isfinite(score["cost"]):
        return target_idx, None, np.inf, False, None
    return target_idx, action, score["cost"], score["accepted"], _pack_trace(action, res, goal_4d)


def _pack_trace(action, res, goal_4d):
    tip = res["tip_trajectory"]
    times = res["times"]
    rope = res["rope_trajectory"]
    period = float(times[1] - times[0])
    vel = np.diff(tip, axis=0, prepend=tip[:1]) / period
    metrics, reason = quality(res, _ENV.space, _DS_CFG)
    return {
        "action": np.asarray(action, dtype=np.float32),
        "source_goal": np.asarray(goal_4d, dtype=np.float32),
        "tip": tip.astype(np.float32),
        "vel": vel.astype(np.float32),
        "rope": rope.astype(np.float32),
        "tip64": resample(times, tip).astype(np.float32),
        "quality_reason": reason,
        **metrics,
    }


class SwingArchive:
    """Stored swings S with KD-tree lookup over tip paths for closest-trace warm starts."""

    def __init__(self, ds_cfg, env_cfg):
        self.ds_cfg = ds_cfg
        self.env_cfg = env_cfg
        self.swings = []      # list of packed trace dicts
        self.seen_actions = set()
        self.pts = []         # [N_pts, 3]
        self.dirs = []        # [N_pts, 2]
        self.swing_ids = []   # [N_pts]
        self.tree = None

    def add(self, trace):
        if trace is None or trace["quality_reason"] is not None:
            return False
        key = np.asarray(trace["action"], dtype=np.float32).tobytes()
        if key in self.seen_actions:
            return False
        self.seen_actions.add(key)
        tip = trace["tip"]
        vel = trace["vel"]
        spd = np.linalg.norm(vel, axis=1)
        disp = np.linalg.norm(tip - tip[:1], axis=1)
        valid = (
            workspace_cone_mask(tip, self.env_cfg)
            & (spd >= self.ds_cfg["min_tip_speed"])
            & (disp >= self.ds_cfg["min_tip_displacement"])
        )
        frames = np.flatnonzero(valid)
        if not len(frames):
            return False
        sid = len(self.swings)
        self.swings.append(trace)
        for f in frames:
            d2, _, proj_spd = project_arrival(vel[f], tip[f], self.env_cfg["base_pos"])
            if proj_spd >= max(self.ds_cfg["min_tip_speed"], 1.2):
                self.pts.append(tip[f])
                self.dirs.append(d2)
                self.swing_ids.append(sid)
        return True

    def rebuild_index(self):
        if not self.pts:
            self.tree = None
            return
        self.pts_arr = np.asarray(self.pts, dtype=float)
        self.dirs_arr = np.asarray(self.dirs, dtype=float)
        self.sid_arr = np.asarray(self.swing_ids, dtype=np.int64)
        self.tree = cKDTree(self.pts_arr)

    def closest_action(self, goal_4d):
        if self.tree is None:
            return self.swings[0]["action"]
        pos, d_target = goal_4d[:3], goal_4d[3:]
        k = min(48, len(self.pts_arr))
        dists, idxs = self.tree.query(pos, k=k)
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)
        cos_sim = np.clip((self.dirs_arr[idxs] * d_target).sum(axis=1), -1.0, 1.0)
        # Prefer closest tip path with matching arrival direction.
        score = dists + 0.30 * (1.0 - cos_sim)
        best_sid = int(self.sid_arr[idxs[int(np.argmin(score))]])
        return self.swings[best_sid]["action"]


def generate_trace_dataset(out, *, workers=8, num_targets=None, passes=None, seed=None,
                           val_goals_count=None, test_goals_count=None):
    ds_cfg = config("dataset")
    env_cfg = config("env")
    tr_cfg = config("train")
    trace_cfg = tr_cfg["trace"]
    seed = ds_cfg["seed"] if seed is None else seed
    num_targets = trace_cfg["num_targets"] if num_targets is None else num_targets
    passes = trace_cfg["passes"] if passes is None else passes
    val_goals_count = trace_cfg["val_targets"] if val_goals_count is None else val_goals_count
    test_goals_count = trace_cfg["test_targets"] if test_goals_count is None else test_goals_count

    rng = np.random.default_rng(seed)
    # Sample 4D targets inside the 30-deg cone (train region only so val/test stay disjoint).
    targets = build_cone_goals(num_targets, "train", ds_cfg, rng)
    val_goals = build_cone_goals(val_goals_count, "val", ds_cfg, np.random.default_rng(seed + 101))
    test_goals = build_cone_goals(test_goals_count, "test", ds_cfg, np.random.default_rng(seed + 202))

    # Write held-out workspace goal files cleanly.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA_DIR / "workspace_val.npz", split="val", goals=val_goals)
    np.savez_compressed(DATA_DIR / "workspace.npz", split="test", goals=test_goals)

    archive = SwingArchive(ds_cfg, env_cfg)
    _init_worker()

    # Step 1: Initialize stored swings S from reference swing(s) (Algorithm 1 Line 1).
    g_ref = None
    for idx, w_ref in enumerate(REFERENCE_SWINGS):
        sp = _ENV.space.plan(w_ref)
        w_adj = np.r_[w_ref[:-1], float(sp.x[-1])]
        res = execute_trace(_ENV, w_adj)
        if res["valid"]:
            tip = res["tip_trajectory"]
            vel = np.diff(tip, axis=0, prepend=tip[:1]) / _ENV.period
            cone = workspace_cone_mask(tip, env_cfg) & (np.linalg.norm(vel, axis=1) >= ds_cfg["min_tip_speed"])
            if cone.any():
                mid = np.flatnonzero(cone)[len(np.flatnonzero(cone)) // 2]
                d2, _, _ = project_arrival(vel[mid], tip[mid], env_cfg["base_pos"])
                goal_seed = np.r_[tip[mid], d2].astype(np.float32)
                if g_ref is None:
                    g_ref = goal_seed
                archive.add(_pack_trace(w_adj, res, goal_seed))
    if g_ref is None:
        raise RuntimeError("Reference swing failed to hit cone")
    # Order targets nearest to g_ref first (Algorithm 1 Line 3).
    order = np.argsort(np.linalg.norm(targets[:, :3] - g_ref[:3], axis=1))
    targets = targets[order]
    solved = np.zeros(len(targets), dtype=bool)
    solved_actions = [None] * len(targets)
    solved_costs = np.full(len(targets), np.inf)
    solved_traces = [None] * len(targets)

    t0 = perf_counter()
    # Parallel exploratory whip seeds before CEM expansion.
    n_seed = int(trace_cfg.get("seed_rollouts", 320))
    batch_size = max(workers * 3, 16)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for packed in pool.map(_sample_seed_job, [seed + 5000 + i for i in range(n_seed)], chunksize=4):
            if packed is not None:
                archive.add(packed)
        archive.rebuild_index()
        print(f"TRACE seed archive: S={len(archive.swings)}, pts={len(archive.pts)} ({perf_counter() - t0:.1f}s)",
              flush=True)
        # Lines 2-8: P passes of closest-tip-path warm-started CEM.
        for p in range(passes):
            unsolved_idx = np.flatnonzero(~solved)
            if not len(unsolved_idx):
                break
            newly_solved = 0
            for start_i in range(0, len(unsolved_idx), batch_size):
                chunk = unsolved_idx[start_i:start_i + batch_size]
                jobs = []
                for ti in chunk:
                    w0 = archive.closest_action(targets[ti])
                    jobs.append((
                        int(ti), targets[ti], w0,
                        seed + 10000 * (p + 1) + int(ti),
                        trace_cfg["cem_population"], trace_cfg["cem_generations"],
                        trace_cfg["cem_elite_frac"], trace_cfg["warm_noise_scale"],
                    ))
                for ti, g4, act, cost, accepted, packed in pool.map(_cem_solve_job, jobs, chunksize=1):
                    if packed is not None:
                        archive.add(packed)
                    if accepted and act is not None:
                        solved[ti] = True
                        solved_actions[ti] = act
                        solved_costs[ti] = cost
                        solved_traces[ti] = packed
                        newly_solved += 1
                archive.rebuild_index()
                print(f"  pass {p + 1} batch {start_i + len(chunk)}/{len(unsolved_idx)}: "
                      f"solved {solved.sum()}/{len(targets)} ({100*solved.mean():.1f}%), "
                      f"S={len(archive.swings)}, {perf_counter() - t0:.1f}s", flush=True)
            cov = 100.0 * solved.mean()
            print(f"TRACE pass {p + 1}/{passes}: +{newly_solved} solved "
                  f"({solved.sum()}/{len(targets)} = {cov:.1f}%), S={len(archive.swings)}, "
                  f"{perf_counter() - t0:.1f}s", flush=True)

        # Line 9: Refine solved targets from neighboring actions in spanning-tree order.
        solved_ids = np.flatnonzero(solved)
        if len(solved_ids) > 2:
            from scipy.sparse.csgraph import breadth_first_order
            pts_solved = targets[solved_ids, :3]
            dist_mat = np.linalg.norm(pts_solved[:, None] - pts_solved[None, :], axis=2)
            mst = minimum_spanning_tree(dist_mat).toarray()
            order_mst = breadth_first_order(mst + mst.T, 0, directed=False, return_predecessors=False)
            tree_kd = cKDTree(pts_solved)
            k_nbr = min(trace_cfg["refine_neighbors"] + 1, len(solved_ids))
            refine_jobs = []
            for local_i in order_mst:
                ti = int(solved_ids[int(local_i)])
                _, nbrs = tree_kd.query(pts_solved[local_i], k=k_nbr)
                for nbr_local in np.atleast_1d(nbrs):
                    if nbr_local == local_i:
                        continue
                    nbr_ti = int(solved_ids[int(nbr_local)])
                    refine_jobs.append((ti, targets[ti], solved_actions[nbr_ti]))
            improved = 0
            for ti, act, cost, accepted, packed in pool.map(_eval_candidate_job, refine_jobs, chunksize=4):
                if accepted and act is not None and cost < solved_costs[ti]:
                    solved_actions[ti] = act
                    solved_costs[ti] = cost
                    solved_traces[ti] = packed
                    archive.add(packed)
                    improved += 1
            print(f"TRACE spanning-tree refine: {improved} targets improved ({perf_counter() - t0:.1f}s)",
                  flush=True)

    # Line 10: Hindsight relabeling on M <= 1 segments into disjoint train and val splits.
    _write_hindsight_h5(out, archive.swings, ds_cfg, env_cfg, trace_cfg, tr_cfg,
                        len(targets), int(solved.sum()), seed)


def _write_hindsight_h5(out, swings, ds_cfg, env_cfg, trace_cfg, tr_cfg,
                        num_targets, num_solved, seed):
    cell_width = ds_cfg["trace"]["cell_size_m"]
    stride = trace_cfg["hindsight_stride"]
    max_per_swing = trace_cfg["hindsight_max_per_swing"]
    period = env_cfg["control_dt"]

    # Partition swings disjointly (~85% train, ~15% val) so val has unseen swings and unseen cells.
    rng = np.random.default_rng(seed + 77)
    perm = rng.permutation(len(swings))
    n_val_swings = max(1, int(0.15 * len(swings)))
    split_swings = {
        "val": [swings[i] for i in perm[:n_val_swings]],
        "train": [swings[i] for i in perm[n_val_swings:]],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.stem, suffix=".partial.h5", delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(
                schema="trace_4d_v1",
                control_dt=period,
                voxel=cell_width,
                active_joints=tr_cfg.get("active_joints", 5),
                action_dim=config("action").get("waypoints", 4) * tr_cfg.get("active_joints", 5) + 1,
                goal_dim=5,
                trace_targets=num_targets,
                trace_solved=num_solved,
                trace_coverage=float(num_solved / max(num_targets, 1)),
            )
            for split in ("train", "val"):
                rows = []  # (tid, frame, goal_4d, speed)
                kept_swings = []
                cell_counts = Counter()
                angle_cell_counts = Counter()
                for sw in split_swings[split]:
                    tip = sw["tip"]
                    vel = sw["vel"]
                    spd = np.linalg.norm(vel, axis=1)
                    disp = np.linalg.norm(tip - tip[:1], axis=1)
                    mask = (
                        workspace_cone_mask(tip, env_cfg)
                        & region_mask(tip, split, ds_cfg)
                        & (spd >= ds_cfg["min_tip_speed"])
                        & (disp >= ds_cfg["min_tip_displacement"])
                    )
                    frames = np.flatnonzero(mask)[::stride]
                    if not len(frames):
                        continue
                    added_this_swing = 0
                    tid = len(kept_swings)
                    kept_swings.append(sw)
                    for fr in frames:
                        d2, _, proj_spd = project_arrival(vel[fr], tip[fr], env_cfg["base_pos"])
                        if proj_spd < ds_cfg["min_tip_speed"]:
                            continue
                        key = tuple(cells(tip[fr:fr + 1], cell_width)[0].tolist())
                        angle_bin = int(np.floor((np.arctan2(d2[1], d2[0]) + np.pi) / (np.pi / 4.0))) % 8
                        if cell_counts[key] >= 8 or angle_cell_counts[(key, angle_bin)] >= 2:
                            continue
                        cell_counts[key] += 1
                        angle_cell_counts[(key, angle_bin)] += 1
                        g4 = np.r_[tip[fr], d2].astype(np.float32)
                        rows.append((tid, int(fr), g4, float(proj_spd)))
                        added_this_swing += 1
                        if added_this_swing >= max_per_swing:
                            break
                if not rows:
                    raise RuntimeError(f"No hindsight labels generated for split '{split}'")
                lbl = f.create_group(f"{split}/A")
                trj = f.create_group(f"trajectories/{split}/A")
                lbl.create_dataset("goal", data=np.asarray([r[2] for r in rows], dtype=np.float32), compression="lzf")
                lbl.create_dataset("action", data=np.asarray([kept_swings[r[0]]["action"] for r in rows], dtype=np.float32), compression="lzf")
                lbl.create_dataset("frame", data=np.asarray([r[1] for r in rows], dtype=np.int32), compression="lzf")
                lbl.create_dataset("trajectory_id", data=np.asarray([r[0] for r in rows], dtype=np.int32), compression="lzf")
                lbl.create_dataset("speed_m_s", data=np.asarray([r[3] for r in rows], dtype=np.float32), compression="lzf")
                lbl.attrs["audit"] = json.dumps({
                    "swings": len(kept_swings),
                    "labels": len(rows),
                    "unique_cells": len(cell_counts),
                })

                trj.create_dataset("action", data=np.asarray([sw["action"] for sw in kept_swings], dtype=np.float32), compression="lzf")
                trj.create_dataset("tip64", data=np.asarray([sw["tip64"] for sw in kept_swings], dtype=np.float32), compression="lzf")
                trj.create_dataset("curvature_m_inv", data=np.asarray([sw["curvature_m_inv"] for sw in kept_swings], dtype=np.float32), compression="lzf")
                trj.create_dataset("joint_margin", data=np.asarray([sw["joint_margin"] for sw in kept_swings], dtype=np.float32), compression="lzf")
                trj.create_dataset("peak_speed_m_s", data=np.asarray([sw["peak_speed_m_s"] for sw in kept_swings], dtype=np.float32), compression="lzf")
                trj.create_dataset("collision", data=np.asarray([sw["collision"] for sw in kept_swings], dtype=bool), compression="lzf")
                ropes = [sw["rope"] for sw in kept_swings]
                trj.create_dataset("rope_nodes", data=np.concatenate(ropes), compression="lzf")
                trj.create_dataset("offsets", data=np.cumsum([0] + [len(r) for r in ropes]))
                curvs = np.asarray([sw["curvature_m_inv"] for sw in kept_swings])
                spds = np.asarray([sw["peak_speed_m_s"] for sw in kept_swings])
                print(f"TRACE {split}: {len(kept_swings)} swings, {len(rows)} 4D labels, "
                      f"curv median={np.median(curvs):.2f} m^-1, peak_spd median={np.median(spds):.2f} m/s",
                      flush=True)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DATA_DIR / "initial/dense_trace.h5")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--targets", type=int)
    parser.add_argument("--passes", type=int)
    parser.add_argument("--val-goals", type=int)
    parser.add_argument("--test-goals", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    generate_trace_dataset(
        args.out, workers=args.workers, num_targets=args.targets, passes=args.passes,
        val_goals_count=args.val_goals, test_goals_count=args.test_goals, seed=args.seed,
    )


if __name__ == "__main__":
    main()
