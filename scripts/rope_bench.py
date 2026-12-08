"""Run static, release, and driven tests on the stand-alone MuJoCo rope bench."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from envs.config import RUNS_DIR, config
from envs.rope_bench import RECOIL_START, TRIAL_SECONDS, RopeBench


def centerline_deviation(points):
    """Maximum orthogonal distance to the end-to-end line, in metres."""
    offsets = points - points[:, :1]
    chord = offsets[:, -1:]
    chord_norm = np.linalg.norm(chord, axis=2)
    deviation = np.linalg.norm(np.cross(offsets, chord), axis=2) / np.maximum(chord_norm, 1e-12)
    return np.where(chord_norm[:, 0] > 1e-12, deviation.max(axis=1),
                    np.linalg.norm(offsets, axis=2).max(axis=1))


def maximum_height_rise(height):
    """Largest upward excursion from an earlier height in a sampled window."""
    return float(np.max(height - np.minimum.accumulate(height, axis=0)))


def metrics(trial, result, settings):
    summary = {key: result[key] for key in (
        "completed", "first_contact_s", "min_contact_distance_m", "warnings", "moving_mass_kg")}
    times, rope = result["times"], result["rope_m"]
    if not len(times):
        return summary
    lengths = np.linalg.norm(np.diff(rope, axis=1), axis=2)
    rest_length = settings["length"] / settings["links"]
    chord = np.linalg.norm(rope[:, -1] - rope[:, 0], axis=1) / lengths.sum(axis=1)
    shape = rope[-1]
    tip = rope[:, -1]
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) / settings["control_dt"]
    summary.update(
        last_recorded_s=float(times[-1]), final_max_qvel=float(result["max_qvel"][-1]),
        max_segment_strain=float(np.max(np.abs(lengths / rest_length - 1))),
        initial_chord_ratio=float(chord[0]), min_chord_ratio=float(chord.min()),
        final_chord_ratio=float(chord[-1]),
        minimum_centerline_height_m=float(rope[:, :, 2].min()),
        max_centerline_deviation_m=float(centerline_deviation(rope).max()),
        peak_tip_speed_m_s=float(speed.max()) if len(speed) else None,
    )
    impact = result["first_contact_s"]["ground"]
    if impact is not None:
        after_impact = (times >= impact) & (times <= impact + 0.4)
        if after_impact.any():
            heights = rope[after_impact, :, 2]
            summary["max_local_rebound_first_400ms_m"] = maximum_height_rise(heights)
            summary["tip_rebound_first_400ms_m"] = maximum_height_rise(heights[:, -1])
    if trial == "static_sag":
        summary.update(tip_sag_m=float(shape[0, 2] - shape[-1, 2]),
                       horizontal_tip_reach_m=float(np.linalg.norm(shape[-1, :2] - shape[0, :2])))
    elif trial == "free_drop":
        floor_time = result["first_contact_s"]["ground"]
        before = times < floor_time if floor_time is not None else np.ones(len(times), dtype=bool)
        com_z = rope[:, :, 2].mean(axis=1)
        ballistic = com_z[0] - 0.5 * settings["gravity"] * times**2
        summary["max_prefloor_ballistic_com_difference_m"] = float(np.max(np.abs(com_z[before] - ballistic[before])))
    elif trial in {"recoil", "axial_compression", "fast_reciprocation"} and len(times) > 1:
        stage_x = result["stage_displacement_m"]
        summary.update(
            stage_travel_m=float(np.ptp(stage_x)),
            peak_stage_speed_m_s=float(np.max(np.abs(np.diff(stage_x))) / settings["control_dt"]),
            max_stage_tracking_error_m=float(np.max(np.abs(stage_x - result["stage_target_m"]))),
        )
        segments = np.diff(rope, axis=1)
        left, right = segments[:, :-1], segments[:, 1:]
        turn = np.arctan2(np.linalg.norm(np.cross(left, right), axis=2), np.sum(left * right, axis=2))
        curvature = 2 * turn / (lengths[:, :-1] + lengths[:, 1:])
        summary["peak_curvature_m_inv"] = float(curvature.max())
        axial = result["signed_edge_load_n"]
        first = np.flatnonzero(np.isfinite(axial[0]))[0]
        summary["first_mobile_edge_load_at_start_n"] = float(axial[0, first])
        summary["peak_first_mobile_edge_compression_n"] = float(max(-axial[:, first].min(), 0))
        if trial == "recoil":
            # Compare curvature at equal arc-length intervals across meshes.
            s = np.arange(1, settings["links"]) / settings["links"]
            bands = [(0.15, 0.35), (0.40, 0.60), (0.75, 0.95)]
            arrived = []
            for lo, hi in bands:
                active = (times >= RECOIL_START) & ((curvature[:, (s >= lo) & (s <= hi)] > 1).any(axis=1))
                arrived.append(float(times[np.flatnonzero(active)[0]]) if active.any() else None)
            summary["curvature_arrival_s_near_mid_far"] = arrived
    elif trial == "free_oscillation":
        x = tip[:, 0] - rope[:, 0, 0]
        spacing = round(0.50 / settings["control_dt"])
        peaks, _ = find_peaks(x, distance=spacing, prominence=0.005)
        peaks = peaks[x[peaks] > 0.005]
        amplitudes = x[peaks]
        summary["positive_tip_peaks"] = [[float(times[i]), float(x[i])] for i in peaks]
        if len(peaks) > 1:
            gaps = np.diff(times[peaks])
            summary["frequency_hz"] = float(1 / np.median(gaps))
            summary["log_decrement_per_cycle"] = float(np.median(np.log(amplitudes[:-1] / amplitudes[1:])))
    elif trial == "ground_stack":
        summary.update(final_pile_height_m=float(shape[:, 2].max() + settings["radius"]),
                       final_pile_width_m=float(np.linalg.norm(np.ptp(shape[:, :2], axis=0))))
    elif trial == "cylinder_wrap":
        relative = shape[:, [0, 2]] - [0.32, 0.80]
        # Quantify the span near the cylinder surface in the final centerline.
        close = np.abs(np.linalg.norm(relative, axis=1) - (0.12 + settings["radius"])) <= 0.025
        angles = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
        summary.update(near_cylinder_vertex_fraction=float(close.mean()),
                       near_cylinder_wrap_span_deg=float(np.degrees(np.ptp(angles[close]))) if close.any() else 0.0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "rope_validation/current/bench")
    parser.add_argument("--trials", nargs="+", choices=list(TRIAL_SECONDS), default=list(TRIAL_SECONDS))
    parser.add_argument("--dt", type=float, help="Optional physics-step override for convergence checks")
    args = parser.parse_args()
    settings = config("env")
    if args.dt is not None:
        period = settings["control_dt"]
        if not np.isfinite(args.dt) or args.dt <= 0 or not np.isclose(
            round(period / args.dt) * args.dt, period, rtol=0, atol=1e-10
        ):
            parser.error("--dt must be a positive integer subdivision of the recording period")
        settings["dt"] = args.dt
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.trials:
        result = RopeBench(settings, name).run()
        report[name] = metrics(name, result, settings)
        np.savez_compressed(args.out / f"{name}.npz",
                            **{k: v for k, v in result.items() if isinstance(v, np.ndarray)})
        print(name, json.dumps(report[name], allow_nan=False), flush=True)
    summary = {"settings": settings, "trials": report}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
