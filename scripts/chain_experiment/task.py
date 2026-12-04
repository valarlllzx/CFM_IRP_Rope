"""Task scoring shared by offline search and online evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from envs.config import config
from envs.trajectory import resample


SETTINGS = config("chain")
OUT = Path("runs/chain_experiment")
THRESHOLD = config("dataset")["threshold"]
LIMITS = np.array([SETTINGS["local_angle_limit_rad"]] * 9 +
                  [SETTINGS["local_duration_limit_s"]] * 3)
VARIANTS = ("ordinary", "far")


@dataclass
class Geometry:
    horizontal: np.ndarray
    chord: np.ndarray
    speed: np.ndarray
    displacement: np.ndarray

    def far_mask(self):
        return ((self.horizontal >= SETTINGS["far_horizontal_m"])
                & (self.chord >= SETTINGS["far_chord_m"])
                & (self.speed >= SETTINGS["far_speed_m_s"])
                & (self.displacement >= SETTINGS["far_displacement_m"]))

    def far_penalty(self):
        return (np.maximum(SETTINGS["far_horizontal_m"] - self.horizontal, 0)
                + np.maximum(SETTINGS["far_chord_m"] - self.chord, 0)
                + 0.08 * np.maximum(SETTINGS["far_speed_m_s"] - self.speed, 0)
                + np.maximum(SETTINGS["far_displacement_m"] - self.displacement, 0))


def geometry(tip, tcp, period):
    delta = tip - tcp
    movement = np.diff(tip, axis=-2, prepend=tip[..., :1, :])
    return Geometry(np.linalg.norm(delta[..., :2], axis=-1), np.linalg.norm(delta, axis=-1),
                    np.linalg.norm(movement, axis=-1) / period,
                    np.linalg.norm(tip - tip[..., :1, :], axis=-1))


def feedback(result):
    return resample(result["times"], result["tip_trajectory"] - result["tcp_trajectory"])


def measure(result, goal, task):
    tip = result["tip_trajectory"]
    difference = goal - tip
    distance = np.linalg.norm(difference, axis=-1)
    geom = geometry(tip, result["tcp_trajectory"], result["times"][1] - result["times"][0])
    nearest = int(distance.argmin())
    eligible = geom.far_mask()
    qualifying = np.where(eligible, distance, np.inf)
    far_hit = bool(np.min(qualifying) <= THRESHOLD)
    if task == "far":
        hit = far_hit
        shaped = distance + 1.8 * geom.far_penalty()
        selected = int(qualifying.argmin()) if hit else int(shaped.argmin())
        # An exact hit always outranks a nonqualifying close pass during CMA-ES.
        cost = float(distance[selected]) if hit else float(shaped[selected] + THRESHOLD)
        strict = float(np.min(qualifying)) if eligible.any() else None
    else:
        selected = nearest
        hit = bool(distance[nearest] <= THRESHOLD)
        cost = strict = float(distance[nearest])
    return {"success": hit, "far_success": far_hit, "cost": cost, "strict_error_m": strict,
            "geometric_error_m": float(distance[nearest]),
            "error_vector": difference[selected].tolist(), "horizontal_m": float(geom.horizontal[selected]),
            "chord_m": float(geom.chord[selected]), "speed_m_s": float(geom.speed[selected]),
            "frame": selected}


def episode(env, goal, action, task, *, record_motion=False):
    env.reset(goal)
    result = env.execute(action, record_full=False, record_tcp=True, record_pose=record_motion)
    if not result["valid"]:
        return {"valid": False, "executed": result["executed"], "reason": result.get("reason")}
    scored = {"valid": True, "executed": True, "action": np.asarray(action).tolist(),
              **measure(result, goal, task), "trajectory": feedback(result).tolist()}
    if record_motion:
        times = result["times"]
        scored.update(tip64=resample(times, result["tip_trajectory"]).tolist(),
                      tcp64=resample(times, result["tcp_trajectory"]).tolist(),
                      pose64=resample(times, result["tcp_orientation_trajectory"]).tolist())
    return scored
