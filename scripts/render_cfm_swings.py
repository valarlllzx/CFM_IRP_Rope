"""Render CFM-generated swings so the rope's flexing can be inspected by eye.

The CFM checkpoint was trained on the previous (composite-cable) dynamics, so
its actions are not guaranteed to hit under the MuJoCo 4 flex rope. That is
fine here: this script only asks "what does the rope look like while these
actions execute", not "do they succeed".

Runs on the rope_manip venv because that is the one with MuJoCo 4.0.1.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from envs.config import ROOT
from envs.rope_env import RopeEnv
from models.initial_cfm import InitialCFM


class Normalizer:
    """Minimal copy of datasets.dataset.Normalizer (that module imports h5py)."""

    def __init__(self, stats):
        self.stats = stats

    def encode(self, rows):
        return {key: (value - self.stats[key][0]) / self.stats[key][1]
                for key, value in rows.items()}

    def decode_action(self, value):
        mean, stdev = self.stats["action"]
        return value * stdev + mean


def propose(model, normalizer, goal, generator, steps, count):
    """Same sampling path as models.policy.Policy.propose, without its h5py import."""
    batch = {"goal": torch.as_tensor(np.asarray(goal), dtype=torch.float32)
             .unsqueeze(0).expand(count, 3)}
    with torch.inference_mode():
        sample = model.sample(normalizer.encode(batch), generator, steps)
    return normalizer.decode_action(sample).numpy()


_FLOW_KEYS = ("blocks", "goal_bands", "solver", "time_logit_mean",
              "condition_dropout", "guidance", "temperature")


def load_cfm(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    stored = checkpoint.get("flow", {})
    options = {key: stored[key] for key in _FLOW_KEYS if key in stored}
    model = InitialCFM(checkpoint["width"], checkpoint.get("action_dim", 12), **options)
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), Normalizer(checkpoint["normalizer"])


def rope_angles(rope):
    """Max and mean angle between adjacent segments, in degrees."""
    segments = np.diff(rope, axis=1)
    lengths = np.linalg.norm(segments, axis=2, keepdims=True)
    unit = segments / np.maximum(lengths, 1e-12)
    cos = np.sum(unit[:, :-1] * unit[:, 1:], axis=2)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return angle.max(axis=1), angle.mean(axis=1)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", type=Path, default=ROOT / "runs/global_cfm_dense/checkpoint.pt")
    cli.add_argument("--goals", type=Path, nargs="*", help="3D goals; default uses a spread")
    cli.add_argument("--proposals", type=int, default=8, help="candidates per goal, first N rendered")
    cli.add_argument("--steps", type=int, default=16)
    cli.add_argument("--seed", type=int, default=17)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/mujoco4/validation/cfm_swings.gif")
    cli.add_argument("--width", type=int, default=640)
    cli.add_argument("--height", type=int, default=480)
    args = cli.parse_args()

    torch.set_num_threads(4)
    model, normalizer = load_cfm(args.model)
    env = RopeEnv(active_joints=5, settings_overrides={"settle_limit": 8}, visual=True)
    goals = ([np.array(g) for g in args.goals] if args.goals else [
        np.array([-0.25, -0.52, 0.52]),
        np.array([0.10, 0.30, 0.70]),
        np.array([-0.45, 0.10, 0.35]),
    ])

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    frames, stats = [], []
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    with mj.Renderer(env.model, height=args.height, width=args.width) as renderer:
        for goal_index, goal in enumerate(goals):
            actions = propose(model, normalizer, goal,
                              torch.Generator().manual_seed(args.seed + goal_index),
                              args.steps, args.proposals)
            valid = [a for a in actions if _plans(env, a)]
            print(f"goal {goal_index} {goal.round(2)}: {len(valid)}/{len(actions)} feasible", flush=True)
            for trial, action in enumerate(valid[:args.proposals]):
                env.reset(goal)
                local = []

                def render(data, tick, goal_index=goal_index, trial=trial):
                    if tick % 3:
                        return
                    renderer.update_scene(data, camera="overview", scene_option=options)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame, "RGBA")
                    draw.rounded_rectangle((10, 10, 430, 40), radius=5, fill=(12, 20, 28, 210))
                    draw.text((18, 14), f"goal {goal_index}  trial {trial}  t={data.time:.2f}s",
                              font=font, fill="white")
                    frames.append(frame)

                result = env.execute(action, on_frame=render, record_full=False, record_rope=True)
                if not result["valid"]:
                    print(f"  trial {trial}: invalid ({result.get('reason')})", flush=True)
                    continue
                max_angle, mean_angle = rope_angles(result["rope_trajectory"])
                tip = result["tip_trajectory"]
                speed = np.linalg.norm(np.diff(tip, axis=0), axis=1).max() / (result["times"][1] - result["times"][0])
                error = np.linalg.norm(tip - goal, axis=1).min()
                stats.append(dict(goal=goal_index, trial=trial, max_angle=float(max_angle.max()),
                                  mean_angle=float(mean_angle.mean()), tip_speed=float(speed),
                                  error_cm=100 * float(error)))
                print(f"  trial {trial}: bend {max_angle.max():5.1f} deg  tip {speed:4.2f} m/s  "
                      f"miss {100*error:5.1f} cm", flush=True)
                # Hold the final frame so each swing is visible
                frames.extend([frames[-1]] * 8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=45, loop=0, optimize=False)
    print(f"wrote {args.out} ({len(frames)} frames)", flush=True)
    if stats:
        bends = np.array([s["max_angle"] for s in stats])
        speeds = np.array([s["tip_speed"] for s in stats])
        print(f"max segment angle: median {np.median(bends):.1f} deg, range [{bends.min():.1f}, {bends.max():.1f}]")
        print(f"tip speed:         median {np.median(speeds):.2f} m/s, range [{speeds.min():.2f}, {speeds.max():.2f}]")


def _plans(env, action):
    try:
        env.space.plan(action)
    except ValueError:
        return False
    return True


if __name__ == "__main__":
    main()
