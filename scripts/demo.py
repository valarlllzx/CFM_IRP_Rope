"""Replay a hand-specified swing or a saved learned policy as an animated GIF."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import goal_error
from models.policy import load_policy
from scripts.solve import solve


MANUAL_ACTION = np.array([-0.41, -1.42, 0.72, 0.59, -1.53, 0.55, 0.67, -1.19, 0.36,
                          0.50, 0.74, 0.49])


def replay(env, goal, actions, out):
    frames = []
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    with mj.Renderer(env.model, height=480, width=640) as renderer:
        for trial, action in enumerate(actions, start=1):
            env.reset(goal)
            def render(data, tick):
                if tick % 4:
                    return
                renderer.update_scene(data, camera="overview", scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame, "RGBA")
                draw.rounded_rectangle((12, 12, 370, 42), radius=5, fill=(12, 20, 28, 205))
                draw.text((21, 16), f"UR5e  |  Trial {trial}/{len(actions)}  |  {data.time:.2f} s",
                          font=font, fill="white")
                frames.append(frame)
            result = env.execute(action, on_frame=render)
            if not result["valid"]:
                raise RuntimeError(result["reason"])
            error, _ = goal_error(result["tip_trajectory"], goal)
            final = frames[-1].copy()
            draw = ImageDraw.Draw(final, "RGBA")
            draw.rounded_rectangle((12, 50, 250, 81), radius=5, fill=(12, 20, 28, 205))
            draw.text((21, 54), f"Closest approach {100*error:.1f} cm", font=font, fill="white")
            frames.extend([final] * 15)
            print(f"trial {trial}: {100*error:.2f} cm", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", nargs=3, type=float)
    parser.add_argument("--physics", default="A", choices=config("dataset")["test_physics"])
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/demo.gif"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data, training = config("dataset"), config("train")
    scale = RopeScales(*data["test_physics"][args.physics])
    env = RopeEnv(scale)
    goal = args.goal
    actions = [MANUAL_ACTION]
    if args.run:
        if goal is None:
            parser.error("--run requires an explicit --goal")
        initial = load_policy(args.run / "initial/checkpoint.pt")
        refinement = load_policy(args.run / "refine/checkpoint.pt")
        history = solve(env, np.asarray(goal), initial, refinement, trials=training["max_trials"],
                        seed=args.seed, steps=training["euler_steps"], proposals=training["max_proposals"],
                        threshold=data["threshold"])
        actions = [trial["action"] for trial in history if trial["error"] is not None]
        if not actions:
            raise RuntimeError("no valid completed policy rollout to render")
    elif goal is None:
        result = env.execute(MANUAL_ACTION)
        if not result["valid"]:
            raise RuntimeError(result["reason"])
        goal = result["tip_trajectory"][round(0.65 * len(result["times"]))]
    replay(RopeEnv(scale, visual=True), np.asarray(goal), actions, args.out)


if __name__ == "__main__":
    main()
