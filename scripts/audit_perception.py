"""Audit the 4-camera RGB-D perception on a set of randomized obstacle scenes.

For each scene this renders the four depth views, extracts foreground points,
clusters them, and compares the fitted AABBs against the ground-truth obstacle
geometry. It reports the detection count, per-axis box error, and slot-encoding
agreement with the oracle encoding, so perception regressions surface before
they reach training or evaluation.

Run it after changing camera poses, cluster thresholds, or inflation margins:

    python -m scripts.audit_perception --scenes 60 --workers 4
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from datasets.obstacle_scenes import sample_scene_set
from envs.config import ROOT, RUNS_DIR, config
from envs.obstacles import ObstacleSpec
from envs.rgbd_perception import (
    OBSTACLE_SLOT_DIM,
    RGBD_CAMERAS,
    capture_rgbd_views,
    encode_obstacle_slots,
    obstacle_specs_to_boxes,
    perceive_scene,
)
from envs.rope_env import RopeEnv


def _entries(specs):
    return [
        {"type": s.shape, "size": list(s.size),
         "pos": list(s.pos) if s.pos is not None else None,
         "fromto": list(s.fromto) if s.fromto is not None else None,
         "euler": list(s.euler) if s.euler is not None else None,
         "rgba": list(s.rgba), "label": s.label}
        for s in specs
    ]


def _match(detected, gt):
    """Greedy nearest-centre matching; returns (pairs, unmatched_det, unmatched_gt)."""
    remaining = list(range(len(gt)))
    pairs = []
    for di, box in enumerate(detected):
        if not remaining:
            break
        best = min(remaining, key=lambda gi: float(np.linalg.norm(box.center - gt[gi].center)))
        pairs.append((di, best))
        remaining.remove(best)
    unmatched_det = [di for di in range(len(detected)) if di not in {p[0] for p in pairs}]
    return pairs, unmatched_det, remaining


def _audit_job(job):
    goal, entries, allow_contact, inflate_m = job
    specs = tuple(ObstacleSpec.from_entry(e) for e in entries)
    env = RopeEnv(visual=True, obstacles=specs)
    env.reset(goal)
    result = perceive_scene(env, inflate_m=inflate_m, allow_contact=float(allow_contact))
    gt_raw = obstacle_specs_to_boxes(specs, inflate_m=0.0)
    gt_inflated = obstacle_specs_to_boxes(specs, inflate_m=inflate_m,
                                          allow_contact=float(allow_contact))

    pairs, unmatched_det, unmatched_gt = _match(list(result.raw_boxes), gt_raw)
    raw_err = []
    for di, gi in pairs:
        det, ref = result.raw_boxes[di], gt_raw[gi]
        raw_err.append(float(max(np.max(np.abs(np.asarray(det.p_min) - np.asarray(ref.p_min))),
                                 np.max(np.abs(np.asarray(det.p_max) - np.asarray(ref.p_max))))))
    pairs_inf, _, unmatched_gt_inf = _match(list(result.boxes), gt_inflated)
    inf_err = []
    for di, gi in pairs_inf:
        det, ref = result.boxes[di], gt_inflated[gi]
        inf_err.append(float(max(np.max(np.abs(np.asarray(det.p_min) - np.asarray(ref.p_min))),
                                 np.max(np.abs(np.asarray(det.p_max) - np.asarray(ref.p_max))))))

    # Slot encoding from perception vs oracle (DeepSets is order-invariant).
    base = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
    from scripts.solve import oracle_obstacle_boxes
    rgbd_slots = encode_obstacle_slots(result.boxes, goal, base_pos=base, max_slots=4,
                                       allow_contact=float(allow_contact))
    oracle_slots = encode_obstacle_slots(oracle_obstacle_boxes(specs, inflate_m=inflate_m), goal,
                                         base_pos=base, max_slots=4,
                                         allow_contact=float(allow_contact))
    n = len(specs)
    slot_err = float(np.max(np.abs(rgbd_slots[:n] - oracle_slots[:n]))) if n else 0.0

    # Foreground point cloud size (perception density) and depth-view sanity.
    depths, frames = capture_rgbd_views(env)
    coverage = [float(np.mean((d > 0.15) & (d < 6.0))) for d in depths]
    return {
        "n_gt": n,
        "n_det_raw": len(result.raw_boxes),
        "n_det_inf": len(result.boxes),
        "count_ok": len(result.raw_boxes) == n,
        "raw_err_max": float(np.max(raw_err)) if raw_err else 0.0,
        "inf_err_max": float(np.max(inf_err)) if inf_err else 0.0,
        "unmatched_det": len(unmatched_det),
        "unmatched_gt": len(unmatched_gt),
        "unmatched_gt_inf": len(unmatched_gt_inf),
        "slot_err_max": slot_err,
        "points": int(len(result.points)),
        "depth_coverage": coverage,
        "cameras": list(RGBD_CAMERAS),
        "n_views": len(frames),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=60)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=751)
    parser.add_argument("--inflate", type=float, default=0.04)
    parser.add_argument("--tolerance", type=float, default=0.02,
                        help="per-axis AABB error considered a detection success (m)")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "perception_audit.json")
    args = parser.parse_args()

    ds_cfg, env_cfg = config("dataset"), config("env")
    scenes = sample_scene_set(args.scenes, args.split, args.seed + 11, ds_cfg, env_cfg)
    jobs = [(s["goal"], _entries(s["obstacles"]), s["allow_contact"], args.inflate) for s in scenes]
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = list(pool.map(_audit_job, jobs, chunksize=1))

    total_gt = sum(r["n_gt"] for r in records)
    matched_ok = sum(
        r["n_det_raw"] - r["unmatched_det"] for r in records
    )
    err = [r["raw_err_max"] for r in records if r["n_gt"]]
    summary = {
        "scenes": len(records),
        "ground_truth_boxes": total_gt,
        "detected_boxes": sum(r["n_det_raw"] for r in records),
        "matched_boxes": matched_ok,
        "count_match_rate": float(np.mean([r["count_ok"] for r in records])),
        "per_box_error_median_cm": 100 * float(np.median(err)) if err else None,
        "per_box_error_p90_cm": 100 * float(np.percentile(err, 90)) if err else None,
        "within_tolerance_rate": float(np.mean([e <= args.tolerance for e in err])) if err else None,
        "inflated_error_median_cm": 100 * float(np.median([r["inf_err_max"] for r in records if r["n_gt"]])) if total_gt else None,
        "slot_error_median": float(np.median([r["slot_err_max"] for r in records if r["n_gt"]])) if total_gt else None,
        "mean_foreground_points": float(np.mean([r["points"] for r in records])),
        "cameras": RGBD_CAMERAS,
        "slot_dim": OBSTACLE_SLOT_DIM,
        "inflate_m": args.inflate,
        "seconds": perf_counter() - t0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "records": records}, indent=2),
                        encoding="utf-8")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
