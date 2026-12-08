"""Capture RGB-D imagery and point clouds for the successful scenes in a label set.

The dataset builder stores obstacle *slots*; this script re-renders the same
scenes so the perception output can be inspected as images. For each successful
scene it saves the four depth views, an RGB view, the merged foreground point
cloud, the fitted AABBs, and a top-down projection, plus a JSON record of the
goal, the oracle slots, and the perceived slots.

    python -m scripts.capture_scene_clouds --labels data/mujoco4/initial/obstacles_dense.h5 \
        --split train --count 12 --out runs/mujoco4/figures/scene_clouds
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from envs.config import ROOT, RUNS_DIR
from envs.obstacles import ObstacleSpec
from envs.rgbd_perception import (
    RGBD_CAMERAS,
    capture_rgbd_views,
    encode_obstacle_slots,
    perceive_scene,
)
from envs.rope_env import RopeEnv
from scripts.solve import oracle_obstacle_boxes


def _save_png(path, array):
    from PIL import Image
    Image.fromarray(array).save(path)


def _depth_to_image(depth, max_depth=4.0):
    d = np.asarray(depth, dtype=np.float32)
    valid = (d > 0.15) & (d < max_depth)
    img = np.zeros(d.shape + (3,), dtype=np.uint8)
    norm = np.clip((d - 0.15) / (max_depth - 0.15), 0.0, 1.0)
    img[..., 0] = (255 * (1.0 - norm)).astype(np.uint8)
    img[..., 1] = (255 * (1.0 - np.abs(norm - 0.5) * 2.0)).astype(np.uint8)
    img[..., 2] = (255 * norm).astype(np.uint8)
    img[~valid] = 0
    return img


def _top_down(points, boxes, goal, size=480, extent=((-1.0, 1.0), (1.4, 3.0))):
    """Top-down XY scatter of the foreground cloud with box footprints and goal."""
    from PIL import Image, ImageDraw
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    (x0, x1), (y0, y1) = extent

    def to_px(x, y):
        u = int((x - x0) / (x1 - x0) * (size - 1))
        v = int((y1 - y) / (y1 - y0) * (size - 1))
        return u, v

    if len(points):
        u = ((points[:, 0] - x0) / (x1 - x0) * (size - 1)).astype(int)
        v = ((y1 - points[:, 1]) / (y1 - y0) * (size - 1)).astype(int)
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        canvas[v[ok], u[ok]] = (120, 200, 255)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for box in boxes:
        p_min, p_max = np.asarray(box.p_min), np.asarray(box.p_max)
        a = to_px(p_min[0], p_max[1])
        b = to_px(p_max[0], p_min[1])
        draw.rectangle([a, b], outline=(255, 140, 60), width=2)
    gx, gy = to_px(goal[0], goal[1])
    draw.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), outline=(90, 255, 140), width=2)
    return np.asarray(image)


def _job(job):
    index, goal, entries, allow_contact, out_dir = job
    specs = tuple(ObstacleSpec.from_entry(e) for e in entries)
    env = RopeEnv(visual=True, obstacles=specs)
    env.reset(goal)
    depths, frames, rgbs = capture_rgbd_views(env, include_rgb=True)
    result = perceive_scene(env, allow_contact=float(allow_contact))
    base = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
    perceived = encode_obstacle_slots(result.boxes, goal, base_pos=base, max_slots=4,
                                      allow_contact=float(allow_contact))
    oracle = encode_obstacle_slots(oracle_obstacle_boxes(specs, inflate_m=0.04), goal,
                                   base_pos=base, max_slots=4, allow_contact=float(allow_contact))
    scene_dir = Path(out_dir) / f"scene_{index:04d}"
    scene_dir.mkdir(parents=True, exist_ok=True)
    for name, depth, rgb in zip(RGBD_CAMERAS, depths, rgbs):
        _save_png(scene_dir / f"{name}_depth.png", _depth_to_image(depth))
        _save_png(scene_dir / f"{name}_rgb.png", rgb)
    _save_png(scene_dir / "top_down.png", _top_down(result.points, result.boxes, goal))
    np.savez_compressed(
        scene_dir / "cloud.npz",
        points=result.points.astype(np.float32),
        cluster_ids=result.cluster_ids.astype(np.int32),
        box_bounds=np.asarray([[b.p_min, b.p_max] for b in result.boxes], dtype=np.float32),
        goal=np.asarray(goal, dtype=np.float32),
        perceived_slots=perceived,
        oracle_slots=oracle,
    )
    return {
        "scene": f"scene_{index:04d}",
        "goal": [float(v) for v in goal],
        "n_obstacles": len(specs),
        "n_detected": len(result.boxes),
        "n_points": int(len(result.points)),
        "allow_contact": bool(allow_contact),
        "perceived_slots": perceived.tolist(),
        "oracle_slots": oracle.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path,
                        default=ROOT / "data/mujoco4/initial/obstacles_dense.h5")
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "figures/scene_clouds")
    args = parser.parse_args()

    import h5py
    with h5py.File(args.labels) as f:
        scenes = f[f"{args.split}/A/scene_id"][:]
        scenes_path = f.attrs.get(f"{args.split}_source_scenes") or f.attrs.get("source_scenes")
    if scenes_path is None:
        parser.error("label file does not record its source scene file")
    with h5py.File(scenes_path) as sf:
        all_specs = [json.loads(s) for s in sf["specs"].asstr()[:]]
        goals = sf["goal"][:]
        allow = sf["allow_contact"][:]
    unique = list(dict.fromkeys(scenes.tolist()))[:args.count]
    jobs = [(i, goals[cid], all_specs[cid], bool(allow[cid]), args.out) for i, cid in enumerate(unique)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(_job, jobs, chunksize=1))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"captured {len(records)} scenes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
