"""Obstacle-conditioned Part 1 dataset: swings x randomized scenes x hindsight labels.

Pipeline (each stage caches into one h5 so it can be re-run independently):

1. ``swings``  -- sample brisk 5-joint swings, replay them once on nominal physics,
   keep the clean ones with their full rope trajectory.
2. ``scenes``  -- sample randomized obstacle scenes (goal-conditioned geometry),
   then run the 4-camera RGB-D perceptor on each one so both oracle and perceived
   slot encodings are stored.
3. ``labels``  -- for every scene, find swings whose tip passes within the success
   threshold of that scene's goal, keep those that clear the obstacles geometrically,
   and emit (goal, obstacle slots, action) rows.

Why geometric labelling is exact: a non-contacting obstacle leaves the articulated
rope trajectory bit-identical (measured down to an 0.84 cm gap), so a swing replayed
once in the empty scene is also a valid rollout of every scene it clears. Labels are
therefore replay-verified without re-simulating per scene. The one case this cannot
cover is a swing that *uses* an obstacle (allowed contact); those are rejected here
and remain the job of the simulation planner at inference.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import perf_counter

import h5py
import numpy as np
from scipy.spatial import cKDTree

from datasets.build_workspace import region_mask
from datasets.obstacle_scenes import sample_scene, sample_scene_set
from datasets.trace_quality import quality
from envs.config import DATA_DIR, config
from envs.obstacles import ObstacleSpec, rope_obstacle_clearance
from envs.rope_env import RopeEnv
from envs.trajectory import project_arrival, resample, workspace_cone_mask
from scripts.search_obstacle_actions import sample_brisk_action


MAX_SLOTS = 4
SLOT_DIM = 11
# Analytic relabelling is only exact while the rope never touches the obstacle.
# 2 cm is ~3x the measured bit-identity boundary and absorbs voxel-grid error.
MIN_OBSTACLE_CLEARANCE_M = 0.02
ROPE_STRIDE = 2


# ---------------------------------------------------------------- stage 1: swings


_WORKER_ENV = None


def _init_swing_worker():
    global _WORKER_ENV
    _WORKER_ENV = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8.0})


def _sample_swing(seed):
    env = _WORKER_ENV
    if env is None:  # direct call outside the pool (tests)
        env = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8.0})
    rng = np.random.default_rng(seed)
    action = sample_brisk_action(env.space, rng, use_sidearm=True)
    env.reset()
    result = env.execute(action, record_full=False, record_rope=True, collision_substeps=True)
    if not result["valid"]:
        return None
    metrics, reason = quality(result, env.space, config("dataset"))
    if reason is not None:
        return None
    rope = result["rope_trajectory"][::ROPE_STRIDE].astype(np.float32)
    tip = result["tip_trajectory"]
    times = result["times"]
    period = float(times[1] - times[0])
    velocity = np.diff(tip, axis=0, prepend=tip[:1]) / period
    return {
        "action": np.asarray(action, dtype=np.float32),
        "tip": tip.astype(np.float32),
        "vel": velocity.astype(np.float32),
        "rope": rope,
        "times": times.astype(np.float32),
        "tip64": resample(times, tip).astype(np.float32),
        "curvature_m_inv": float(metrics["curvature_m_inv"]),
        "joint_margin": float(metrics["joint_margin"]),
        "peak_speed_m_s": float(metrics["peak_speed_m_s"]),
    }


def build_swings(count, workers, seed, out_path):
    """Stage 1: collect ``count`` clean swings into ``out_path``."""
    t0 = perf_counter()
    rows = []
    batch = max(workers * 8, 32)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_swing_worker) as pool:
        for start in range(0, count, batch):
            jobs = [seed + i for i in range(start, min(start + batch, count))]
            rows.extend(r for r in pool.map(_sample_swing, jobs, chunksize=2) if r is not None)
            print(f"  swings {min(start + batch, count)}/{count}: {len(rows)} clean "
                  f"({perf_counter() - t0:.1f}s)", flush=True)
    if not rows:
        raise RuntimeError("no clean swings collected")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=out_path.stem, suffix=".partial.h5",
                            delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema="obstacle_swings_v1", rope_stride=ROPE_STRIDE,
                           control_dt=config("env")["control_dt"], active_joints=5)
            for key in ("action", "tip64", "curvature_m_inv", "joint_margin", "peak_speed_m_s"):
                f.create_dataset(key, data=np.asarray([r[key] for r in rows]),
                                 compression="lzf")
            # Rollouts are variable length (durations differ): store ragged with offsets.
            for key in ("tip", "vel", "times"):
                arrays = [r[key] for r in rows]
                f.create_dataset(key, data=np.concatenate(arrays), compression="lzf")
                f.create_dataset(f"{key}_offsets",
                                 data=np.cumsum([0] + [len(a) for a in arrays]))
            ropes = [r["rope"] for r in rows]
            f.create_dataset("rope_nodes", data=np.concatenate(ropes), compression="lzf")
            f.create_dataset("rope_offsets", data=np.cumsum([0] + [len(r) for r in ropes]))
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"wrote {len(rows)} swings -> {out_path} ({perf_counter() - t0:.1f}s)", flush=True)
    return len(rows)


# ---------------------------------------------------------------- stage 2: scenes

_WORKER_BASE_ENV = None


def _init_scene_worker():
    """Settle one empty visual scene per worker; scenes then reuse its state."""
    global _WORKER_BASE_ENV
    _WORKER_BASE_ENV = RopeEnv(visual=True)


def _fast_scene_env(base, specs, goal):
    """Build an obstacle scene cheaply from an already-settled empty env's state."""
    import mujoco as mj
    from envs.rope_env import build_model

    model = build_model(base.settings, base.scales, True, base.space.active_joints, specs)
    data = mj.MjData(model)
    data.qpos[:] = base.data.qpos[:]
    data.qvel[:] = base.data.qvel[:]
    if goal is not None:
        data.mocap_pos[0] = goal
    mj.mj_forward(model, data)

    class _Scene:
        pass

    env = _Scene()
    env.model, env.data = model, data
    env.settings = base.settings
    env.scales = base.scales
    env.space = base.space
    env.obstacles = tuple(specs)
    env.rope_vertices = base.rope_vertices
    env.tip_vertex = base.tip_vertex
    return env


def _perceive_scene_job(job):
    """Perceive one scene, reusing the worker's settled empty env when available."""
    goal, entries, allow_contact = job
    from envs.rgbd_perception import encode_obstacle_slots, perceive_scene
    from scripts.solve import oracle_obstacle_boxes

    specs = tuple(ObstacleSpec.from_entry(e) for e in entries)
    if _WORKER_BASE_ENV is not None:
        env = _fast_scene_env(_WORKER_BASE_ENV, specs, goal)
    else:
        env = RopeEnv(visual=True, obstacles=specs)
        env.reset(goal)
    result = perceive_scene(env, allow_contact=float(allow_contact))
    base = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
    rgbd_slots = encode_obstacle_slots(
        result.boxes, goal, base_pos=base, max_slots=MAX_SLOTS,
        allow_contact=float(allow_contact),
    )
    oracle_slots = encode_obstacle_slots(
        oracle_obstacle_boxes(specs, inflate_m=0.04), goal, base_pos=base,
        max_slots=MAX_SLOTS, allow_contact=float(allow_contact),
    )
    bounds = np.zeros((MAX_SLOTS, 6), dtype=np.float32)
    for idx, box in enumerate(result.boxes[:MAX_SLOTS]):
        bounds[idx, :3] = np.asarray(box.p_min, dtype=np.float32)
        bounds[idx, 3:] = np.asarray(box.p_max, dtype=np.float32)
    return rgbd_slots, oracle_slots, len(result.boxes), len(result.raw_boxes), bounds


def _entries(specs):
    return [
        {"type": s.shape, "size": list(s.size),
         "pos": list(s.pos) if s.pos is not None else None,
         "fromto": list(s.fromto) if s.fromto is not None else None,
         "euler": list(s.euler) if s.euler is not None else None,
         "rgba": list(s.rgba), "label": s.label}
        for s in specs
    ]


def build_scenes(count, split, seed, workers, out_path):
    """Stage 2: sample scenes and store oracle + perceived obstacle slots."""
    ds_cfg, env_cfg = config("dataset"), config("env")
    scenes = sample_scene_set(count, split, seed, ds_cfg, env_cfg)
    t0 = perf_counter()
    jobs = [(s["goal"], _entries(s["obstacles"]), s["allow_contact"]) for s in scenes]
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_scene_worker) as pool:
        perceived = list(pool.map(_perceive_scene_job, jobs, chunksize=4))
    print(f"perceived {len(scenes)} {split} scenes ({perf_counter() - t0:.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=out_path.stem, suffix=".partial.h5",
                            delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema="obstacle_scenes_v1", split=split, max_slots=MAX_SLOTS,
                           slot_dim=SLOT_DIM)
            f.create_dataset("goal", data=np.asarray([s["goal"] for s in scenes], dtype=np.float32))
            f.create_dataset("allow_contact",
                             data=np.asarray([float(s["allow_contact"]) for s in scenes], dtype=np.float32))
            f.create_dataset("n_obstacles",
                             data=np.asarray([len(s["obstacles"]) for s in scenes], dtype=np.int32))
            f.create_dataset("kind", data=np.asarray([s["kind"] for s in scenes], dtype=h5py.string_dtype()))
            f.create_dataset("rgbd", data=np.asarray([p[0] for p in perceived], dtype=np.float32))
            f.create_dataset("oracle", data=np.asarray([p[1] for p in perceived], dtype=np.float32))
            f.create_dataset("rgbd_boxes", data=np.asarray([p[2] for p in perceived], dtype=np.int32))
            f.create_dataset("raw_boxes", data=np.asarray([p[3] for p in perceived], dtype=np.int32))
            f.create_dataset("rgbd_bounds", data=np.asarray([p[4] for p in perceived], dtype=np.float32))
            f.create_dataset("specs", data=np.asarray(
                [json.dumps(_entries(s["obstacles"])) for s in scenes], dtype=h5py.string_dtype()))
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    counts = Counter(s["kind"] for s in scenes)
    print(f"wrote {len(scenes)} scenes -> {out_path} kinds={dict(counts)}", flush=True)
    return len(scenes)


# ---------------------------------------------------------------- stage 3: labels


def _blended_curvature(rope, tip, hit_tick, period):
    """Same blend as the action search: full-trajectory and strike-window curvature."""
    from scripts.trajectory_planner import rope_curvature
    strike = rope[max(0, hit_tick // ROPE_STRIDE - 8):hit_tick // ROPE_STRIDE + 2]
    if len(strike) < 3:
        strike = rope
    return 0.55 * rope_curvature(rope) + 0.45 * rope_curvature(strike)


def _swing_split_ids(n_swings, seed, val_fraction=0.15):
    """Disjoint swing ids per split, so one action never labels both train and val."""
    perm = np.random.default_rng(seed + 77).permutation(n_swings)
    n_val = max(1, int(round(val_fraction * n_swings)))
    return {"val": set(perm[:n_val].tolist()), "train": set(perm[n_val:].tolist())}


def build_labels(swings_path, scenes_path, split, out_path, *, max_per_scene=16,
                 max_curvature=None, seed=0):
    """Stage 3: match each scene goal to swing tip frames and emit conditioned rows."""
    ds_cfg, env_cfg = config("dataset"), config("env")
    threshold = ds_cfg["threshold"]
    min_speed = ds_cfg["min_tip_speed"]
    min_disp = ds_cfg["min_tip_displacement"]
    period = float(env_cfg["control_dt"])
    base_pos = env_cfg["base_pos"]
    if max_curvature is None:
        max_curvature = config("train")["initial_cfm"]["planning"].get(
            "max_search_curvature_m_inv")
    t0 = perf_counter()

    with h5py.File(swings_path) as swings_file:
        actions = swings_file["action"][:]
        tip_offsets = swings_file["tip_offsets"][:]
        tips_all = swings_file["tip"][:]
        vel_offsets = swings_file["vel_offsets"][:]
        vels_all = swings_file["vel"][:]
        rope_offsets = swings_file["rope_offsets"][:]
        curvs = swings_file["curvature_m_inv"][:]
        # Rope nodes stay on disk: at 8000 swings the full array is ~360 MB, and
        # only the candidate swings of each scene are ever read.
        rope_nodes = swings_file["rope_nodes"]
        n_swings = len(actions)
        tips = [tips_all[tip_offsets[i]:tip_offsets[i + 1]] for i in range(n_swings)]
        vels = [vels_all[vel_offsets[i]:vel_offsets[i + 1]] for i in range(n_swings)]
        allowed_swings = _swing_split_ids(n_swings, seed)[split]

        # One flat point cloud of every dynamic tip frame of this split's swings.
        frame_rows, frame_ids = [], []
        for sid in sorted(allowed_swings):
            tip, vel = tips[sid], vels[sid]
            speed = np.linalg.norm(vel, axis=1)
            disp = np.linalg.norm(tip - tip[:1], axis=1)
            valid = (speed >= min_speed) & (disp >= min_disp)
            if not valid.any():
                continue
            frames = np.flatnonzero(valid)
            frame_ids.append(np.column_stack((np.full(len(frames), sid), frames)))
            frame_rows.append(tip[frames])
        if not frame_rows:
            raise RuntimeError("no dynamic swing frames available")
        frame_ids = np.vstack(frame_ids)
        frame_pts = np.vstack(frame_rows)
        tree = cKDTree(frame_pts)

        with h5py.File(scenes_path) as f:
            goals = f["goal"][:]
            allow = f["allow_contact"][:]
            rgbd = f["rgbd"][:]
            oracle = f["oracle"][:]
            specs_raw = [json.loads(s) for s in f["specs"].asstr()[:]]

        rows = {key: [] for key in ("goal", "obstacle", "obstacle_rgbd", "action", "scene_id",
                                    "swing_id", "frame", "speed_m_s", "loss_weight")}
        counts = Counter(scenes=len(goals))
        for cid, goal in enumerate(goals):
            specs = tuple(ObstacleSpec.from_entry(e) for e in specs_raw[cid])
            # Candidate tip frames within the hit threshold of this goal.
            idxs = np.asarray(tree.query_ball_point(goal, threshold), dtype=np.int64)
            if not len(idxs):
                counts["no_candidate"] += 1
                continue
            order = np.argsort(np.linalg.norm(frame_pts[idxs] - goal, axis=1))
            chosen, seen_swings = [], set()
            for i in idxs[order]:
                sid, frame = int(frame_ids[i, 0]), int(frame_ids[i, 1])
                if sid in seen_swings:
                    continue
                tip, vel = tips[sid], vels[sid]
                if not workspace_cone_mask(tip[frame:frame + 1], env_cfg)[0]:
                    continue
                if not region_mask(tip[frame:frame + 1], split, ds_cfg)[0]:
                    continue
                d2, _, proj_speed = project_arrival(vel[frame], tip[frame], base_pos)
                if proj_speed < min_speed:
                    continue
                # Obstacle clearance over the whole swing (rope geometry, not the tip).
                if specs:
                    lo, hi = int(rope_offsets[sid]), int(rope_offsets[sid + 1])
                    rope = rope_nodes[lo:hi]
                    if rope_obstacle_clearance(specs, rope) < MIN_OBSTACLE_CLEARANCE_M:
                        continue
                    hit_tick = frame
                    curv_eff = _blended_curvature(rope, tip, hit_tick, period)
                    if max_curvature is not None and curv_eff > float(max_curvature):
                        counts["curvature"] += 1
                        continue
                seen_swings.add(sid)
                dist = float(np.linalg.norm(tip[frame] - goal))
                # Quality weight: closer approach, faster strike, straighter rope.
                weight = (1.0 + 2.0 * (1.0 - dist / threshold)
                          + 0.5 * min(proj_speed / 3.0, 1.5)
                          + 0.5 * max(0.0, 1.0 - curvs[sid] / 8.0))
                chosen.append((sid, frame, d2, proj_speed, weight))
                if len(chosen) >= max_per_scene:
                    break
            if not chosen:
                counts["no_clear_candidate"] += 1
                continue
            for sid, frame, d2, proj_speed, weight in chosen:
                rows["goal"].append(np.r_[tips[sid][frame], d2].astype(np.float32))
                rows["obstacle"].append(oracle[cid])
                rows["obstacle_rgbd"].append(rgbd[cid])
                rows["action"].append(actions[sid])
                rows["scene_id"].append(cid)
                rows["swing_id"].append(sid)
                rows["frame"].append(frame)
                rows["speed_m_s"].append(float(proj_speed))
                rows["loss_weight"].append(float(weight))
            counts["labelled_scenes"] += 1

    if not rows["goal"]:
        raise RuntimeError(f"no {split} labels: {dict(counts)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=out_path.stem, suffix=".partial.h5",
                            delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update(schema="obstacle_labels_v1", split=split, source_swings=str(swings_path),
                           source_scenes=str(scenes_path), threshold=threshold,
                           max_slots=MAX_SLOTS, slot_dim=SLOT_DIM,
                           max_curvature=max_curvature,
                           min_clearance=MIN_OBSTACLE_CLEARANCE_M,
                           audit=json.dumps(counts))
            group = f.create_group(f"{split}/A")
            for key, value in rows.items():
                group.create_dataset(key, data=np.asarray(value), compression="lzf")
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"wrote {len(rows['goal'])} {split} labels -> {out_path} "
          f"({dict(counts)}, {perf_counter() - t0:.1f}s)", flush=True)
    return len(rows["goal"])


def combine(train_path, val_path, out_path):
    """Merge train/val label files into one dataset the trainer can read."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out_path.parent, prefix=out_path.stem, suffix=".partial.h5",
                            delete=False) as scratch:
        tmp = Path(scratch.name)
    try:
        with h5py.File(tmp, "w") as target:
            target.attrs.update(schema="obstacle_dense_v1", max_slots=MAX_SLOTS, slot_dim=SLOT_DIM)
            for split, path in (("train", train_path), ("val", val_path)):
                with h5py.File(path) as src:
                    for key, value in src.attrs.items():
                        if key != "audit":
                            target.attrs[f"{split}_{key}"] = value
                    src.copy(f"{split}/A", target, name=f"{split}/A")
        tmp.replace(out_path)
    finally:
        tmp.unlink(missing_ok=True)
    with h5py.File(out_path) as f:
        print(f"combined -> {out_path}: train={len(f['train/A/goal'])}, val={len(f['val/A/goal'])}",
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("swings", "scenes", "labels", "combine", "all"),
                        default="all")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--swings", type=int, default=1200)
    parser.add_argument("--train-scenes", type=int, default=1200)
    parser.add_argument("--val-scenes", type=int, default=160)
    parser.add_argument("--max-per-scene", type=int, default=16)
    parser.add_argument("--max-curvature", type=float)
    parser.add_argument("--seed", type=int, default=751)
    parser.add_argument("--dir", type=Path, default=DATA_DIR / "initial/obstacles")
    args = parser.parse_args()

    swings_path = args.dir / "swings.h5"
    train_scenes = args.dir / "scenes_train.h5"
    val_scenes = args.dir / "scenes_val.h5"
    train_labels = args.dir / "labels_train.h5"
    val_labels = args.dir / "labels_val.h5"
    combined = args.dir.parent / "obstacles_dense.h5"

    if args.stage in ("swings", "all"):
        build_swings(args.swings, args.workers, args.seed, swings_path)
    if args.stage in ("scenes", "all"):
        build_scenes(args.train_scenes, "train", args.seed + 11, args.workers, train_scenes)
        build_scenes(args.val_scenes, "val", args.seed + 12, args.workers, val_scenes)
    if args.stage in ("labels", "all"):
        for split, scenes_path, out in (("train", train_scenes, train_labels),
                                        ("val", val_scenes, val_labels)):
            build_labels(swings_path, scenes_path, split, out,
                         max_per_scene=args.max_per_scene,
                         max_curvature=args.max_curvature, seed=args.seed)
    if args.stage in ("combine", "all"):
        combine(train_labels, val_labels, combined)


if __name__ == "__main__":
    main()
