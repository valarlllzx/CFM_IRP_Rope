"""Hindsight labels from replayed, collision-free TRACE swings on nominal physics."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from datasets.build_workspace import cells, region_mask
from datasets.trace_quality import execute_trace, quality
from envs.config import DATA_DIR, config
from envs.rope_env import RopeEnv
from envs.trajectory import ActionSpace, resample


def dynamic_mask(tips, settings, period):
    """Frames where the rope is genuinely swinging, not resting."""
    velocity = np.linalg.norm(np.diff(tips, axis=1, prepend=tips[:, :1]), axis=2) / period
    travel = np.linalg.norm(tips - tips[:, :1], axis=2)
    return (velocity >= settings["min_tip_speed"]) & (travel >= settings["min_tip_displacement"])


def workspace_bounds(training_targets, quantiles):
    """Nominal workspace bounds from training goals, keeping low heights reachable."""
    bounds = np.quantile(training_targets, quantiles, axis=0)
    bounds[0, 2] = min(float(bounds[0, 2]), 0.03)
    bounds[1, 2] = min(float(bounds[1, 2]), 1.25)
    return bounds


def source_hits(group, threshold):
    """Retained helper: screen rows hitting their original mining goal."""
    if group["action"].shape[1:] != (21,) or group["tip64"].shape[1:] != (64, 3):
        raise ValueError("TRACE source must contain 21-D actions and 64-frame 3-D tip positions")
    hits = {}
    passing = 0
    for start in range(0, len(group["action"]), 4096):
        sl = slice(start, start + 4096)
        actions, goals, tips = (group[key][sl] for key in ("action", "goal", "tip64"))
        distances = np.linalg.norm(tips - goals[:, None], axis=2).min(axis=1)
        for i in np.flatnonzero(distances <= threshold):
            key = actions[i].tobytes()
            if key not in hits or distances[i] < hits[key][0]:
                hits[key] = (float(distances[i]), start + int(i), actions[i], goals[i])
            passing += 1
    return hits, Counter(source_rows=len(group["action"]), source_hits=passing, unique_hits=len(hits))


def source_candidates(group, split, bounds, settings, max_actions=0, cell_width=0.025, seed=751):
    """Deduplicate all valid swings in ``group`` and prioritize broad voxel coverage.

    Unlike ``source_hits`` (which discarded ~97% of swings that missed the old
    600 sparse mining goals), any dynamic, kinematically clean swing yields
    exact hindsight labels across every spatial cell it traverses.
    """
    if group["action"].shape[1:] != (21,) or group["tip64"].shape[1:] != (64, 3):
        raise ValueError("TRACE source must contain 21-D actions and 64-frame 3-D tip positions")
    actions = group["action"][:]
    tips = group["tip64"][:]
    goals = group["goal"][:]
    _, unique_idx = np.unique(actions, axis=0, return_index=True)
    unique_idx = np.sort(unique_idx)

    space = ActionSpace(5)
    min_margin = settings["trace"]["min_joint_margin"]
    period = config("env")["control_dt"]
    sample_t = None
    kin_idx = []
    for i in unique_idx:
        try:
            spline = space.plan(actions[i])
        except ValueError:
            continue
        if sample_t is None:
            sample_t = np.linspace(0.0, 1.0, 64)
        q = spline(sample_t * spline.x[-1])[:, :5]
        gap = np.minimum(q - space.lower, space.upper - q) / (space.upper - space.lower)
        if float(gap.min()) >= min_margin:
            kin_idx.append(int(i))
    kin_idx = np.asarray(kin_idx, dtype=np.int64)

    sub_tips = tips[kin_idx]
    dyn = dynamic_mask(sub_tips, settings, period)
    row_ids, frames = np.nonzero(dyn)
    pts = sub_tips[row_ids, frames]
    keep = region_mask(pts, split, settings) & np.all((pts >= bounds[0]) & (pts <= bounds[1]), axis=1)
    row_ids, pts = row_ids[keep], pts[keep]
    has_eligible = np.unique(row_ids)
    counts = Counter(
        source_rows=len(actions),
        unique_actions=len(unique_idx),
        spline_margin_ok=len(kin_idx),
        with_eligible_frames=len(has_eligible),
    )

    if not len(has_eligible):
        return [], counts

    if max_actions and len(has_eligible) > max_actions:
        # Greedily select actions that cover the most distinct uncovered cells,
        # shuffled first to break ties without clustering around the old goals.
        rng = np.random.default_rng(seed)
        order = rng.permutation(has_eligible)
        cell_keys = cells(pts, cell_width)
        row_cells = {}
        for r, c in zip(row_ids.tolist(), cell_keys):
            row_cells.setdefault(r, set()).add((int(c[0]), int(c[1]), int(c[2])))
        covered = set()
        chosen, leftover = [], []
        # Two quick passes: first take actions bringing >=2 new cells, then fill budget.
        for r in order:
            rc = row_cells.get(int(r), ())
            novel = sum(1 for c in rc if c not in covered)
            if novel >= 2:
                chosen.append(int(r))
                covered.update(rc)
                if len(chosen) >= max_actions:
                    break
            else:
                leftover.append((novel, int(r)))
        if len(chosen) < max_actions and leftover:
            leftover.sort(key=lambda item: item[0], reverse=True)
            for _, r in leftover[:max_actions - len(chosen)]:
                chosen.append(r)
        selected_rows = [int(kin_idx[r]) for r in chosen]
    else:
        selected_rows = [int(kin_idx[r]) for r in has_eligible]

    candidates = [(idx, actions[idx], goals[idx]) for idx in selected_rows]
    counts["replayed_candidates"] = len(candidates)
    return candidates, counts


def init_worker(settings, bounds):
    global ENV, SETTINGS, BOUNDS
    ENV = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8})
    SETTINGS, BOUNDS = settings, bounds


def replay(job):
    split, (index, action, original_goal) = job
    result = execute_trace(ENV, action)
    if not result["valid"]:
        return "invalid", None
    metrics, reason = quality(result, ENV.space, SETTINGS)
    if reason:
        return reason, None
    tip, times = result["tip_trajectory"], result["times"]
    velocity = np.diff(tip, axis=0) / np.diff(times)[:, None]
    speed = np.r_[0.0, np.linalg.norm(velocity, axis=1)]
    accel = np.diff(velocity, axis=0) / np.diff(times)[1:, None]
    accel_rms = float(np.sqrt(np.square(accel).sum(axis=1).mean()))
    points = tip.astype(np.float32)
    eligible = region_mask(points, split, SETTINGS)
    eligible &= np.all((points >= BOUNDS[0]) & (points <= BOUNDS[1]), axis=1)
    eligible &= (speed >= SETTINGS["min_tip_speed"]) & (
        np.linalg.norm(tip - tip[0], axis=1) >= SETTINGS["min_tip_displacement"]
    )
    frames = np.flatnonzero(eligible)
    if not len(frames):
        return "no_eligible_frame", None
    rank = (
        metrics["curvature_m_inv"] / SETTINGS["trace"]["max_curvature_m_inv"]
        + 0.05 * accel_rms / 9.81
        + SETTINGS["trace"]["min_joint_margin"] / metrics["joint_margin"]
    )
    trace = dict(
        action=action,
        source_row=index,
        source_goal=original_goal,
        quality_score=rank,
        accel_rms_m_s2=accel_rms,
        tip64=resample(times, tip).astype(np.float32),
        **metrics,
    )
    return "qualified", (trace, result["rope_trajectory"].astype(np.float32), frames, speed[frames])


def write_split(file, split, candidates, counts, pool, width, per_voxel=1):
    """Replay qualified candidates and select balanced voxel coverage without single-swing monopoly."""
    candidates_list = []
    for reason, item in pool.map(replay, ((split, cand) for cand in candidates), chunksize=8):
        counts[reason] += 1
        if item is not None:
            candidates_list.append(item)
    if not candidates_list:
        raise ValueError(f"no eligible {split} labels; rejection counts: {dict(counts)}")

    # Gather all (cell -> list of (quality, residual, tid, frame, speed)) first so
    # balanced assignment spreads labels across distinct clean trajectories rather
    # than letting the single lowest-curvature swing claim every voxel it crosses.
    cell_pool = {}
    traces = []
    for tid, (trace, rope, frames, speeds) in enumerate(candidates_list):
        traces.append((trace, rope))
        points = rope[frames, -1]
        keys = cells(points, width)
        residuals = np.linalg.norm(points / width - keys - 0.5, axis=1)
        for frame, speed, key, residual in zip(frames, speeds, keys, residuals):
            cell = (int(key[0]), int(key[1]), int(key[2]))
            cell_pool.setdefault(cell, []).append(
                (float(trace["quality_score"]), float(residual), tid, int(frame), float(speed))
            )

    usage = Counter()
    winners = []
    for cell in sorted(cell_pool):
        entries = cell_pool[cell]
        # Prefer trajectories with fewer assigned voxels first (bucketed by 4 voxels),
        # then quality_score and voxel-center closeness.
        entries.sort(key=lambda e: (usage[e[2]] // 4, e[0], e[1], e[2], e[3]))
        picked_tids = set()
        for _, _, tid, frame, speed in entries:
            if tid in picked_tids:
                continue
            picked_tids.add(tid)
            usage[tid] += 1
            winners.append((tid, frame, speed))
            if len(picked_tids) >= per_voxel:
                break

    labels = file.create_group(f"{split}/A")
    archive = file.create_group(f"trajectories/{split}/A")
    tids = sorted({tid for tid, _, _ in winners})
    remap = {tid: i for i, tid in enumerate(tids)}
    for key in traces[tids[0]][0]:
        archive.create_dataset(key, data=np.array([traces[t][0][key] for t in tids]), compression="lzf")
    ropes = [traces[t][1] for t in tids]
    archive.create_dataset("rope_nodes", data=np.concatenate(ropes), compression="lzf")
    archive.create_dataset("offsets", data=np.cumsum([0] + [len(r) for r in ropes]))
    ids = np.array([w[0] for w in winners])
    frames = np.array([w[1] for w in winners], dtype=np.int32)
    for key, value in dict(
        goal=[traces[t][1][f, -1] for t, f in zip(ids, frames)],
        action=[traces[t][0]["action"] for t in ids],
        frame=frames,
        trajectory_id=[remap[t] for t in ids],
        speed_m_s=np.asarray([w[2] for w in winners], dtype=np.float32),
    ).items():
        labels.create_dataset(key, data=np.asarray(value), compression="lzf")
    counts.update(saved_trajectories=len(tids), labels=len(winners), unique_voxels=len(cell_pool))
    labels.attrs["audit"] = json.dumps(counts)
    print(split, dict(counts), flush=True)


def build(source, out, workers, width=None, max_train=25000, max_val=0, per_voxel=1):
    settings = config("dataset")
    width = settings["trace"]["cell_size_m"] if width is None else width
    if workers < 1 or not np.isfinite(width) or width <= 0:
        raise ValueError("workers and cell width must be positive")
    if out.resolve() == source.resolve():
        raise ValueError("output must differ from the source archive")
    with h5py.File(source) as f:
        training_targets = np.unique(f["train/A/goal"][:], axis=0)
        bounds = workspace_bounds(training_targets, settings["trace"]["workspace_quantiles"])
        train_cands, tr_counts = source_candidates(
            f["train/A"], "train", bounds, settings, max_actions=max_train, cell_width=width, seed=settings["seed"]
        )
        val_cands, va_counts = source_candidates(
            f["val/A"], "val", bounds, settings, max_actions=max_val, cell_width=width, seed=settings["seed"] + 1
        )
    train_keys = {cand[1].tobytes() for cand in train_cands}
    dedup_val = [cand for cand in val_cands if cand[1].tobytes() not in train_keys]
    va_counts["excluded_train_actions"] = len(val_cands) - len(dedup_val)
    val_cands = dedup_val

    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.stem, suffix=".partial.h5", delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as target, ProcessPoolExecutor(
            workers, initializer=init_worker, initargs=(settings, bounds)
        ) as pool:
            target.attrs.update(
                schema="trace_dense_v2",
                source=str(source),
                workspace_bounds=bounds,
                control_dt=config("env")["control_dt"],
                voxel=width,
                per_voxel=per_voxel,
                settings=json.dumps(settings),
                physics="A",
                active_joints=5,
            )
            for split, pool_cands, counts in [("train", train_cands, tr_counts), ("val", val_cands, va_counts)]:
                print(f"{split}: replaying {len(pool_cands)} diverse spline-clean swings", flush=True)
                write_split(target, split, pool_cands, counts, pool, width, per_voxel=per_voxel)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", type=Path, default=DATA_DIR / "initial/swings.h5")
    cli.add_argument("--out", type=Path, default=DATA_DIR / "initial/dense_trace.h5")
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--voxel", type=float)
    cli.add_argument("--per-voxel", type=int, default=1)
    cli.add_argument("--max-train", type=int, default=25000,
                     help="cap replayed unique train swings (0 = all)")
    cli.add_argument("--max-val", type=int, default=0,
                     help="cap replayed unique val swings (0 = all)")
    args = cli.parse_args()
    build(args.source, args.out, args.workers, args.voxel,
          max_train=args.max_train, max_val=args.max_val, per_voxel=args.per_voxel)


if __name__ == "__main__":
    main()
