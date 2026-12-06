"""Render a reference whip swing or a Part 1 single shot."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from datasets.trace_generate import REFERENCE_SWINGS
from envs.config import RUNS_DIR, config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import goal_error, split_goal
from models.policy import load_policy
from scripts.evaluate import DEFAULT_CFM, _start, physics_overrides
from scripts.solve import solve_global_cfm
from scripts.trajectory_planner import TrajectoryPlanner


MANUAL_ACTION = REFERENCE_SWINGS[0]


def replay(env, goal, actions, out, label):
    pos, _ = split_goal(goal)
    frames = []
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default(size=18)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [0.0, 1.10, 1.45]
    camera.distance = 3.20
    camera.azimuth = 18.0
    camera.elevation = -10.0
    with mj.Renderer(env.model, height=480, width=640) as renderer:
        for trial, action in enumerate(actions, start=1):
            env.reset(pos)

            def render(data, tick):
                if tick % 3:
                    return
                renderer.update_scene(data, camera=camera, scene_option=options)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame, "RGBA")
                draw.rounded_rectangle((12, 12, 420, 42), radius=5, fill=(12, 20, 28, 205))
                draw.text((21, 16), f"{label}  |  Trial {trial}/{len(actions)}  |  {data.time:.2f} s",
                          font=font, fill="white")
                frames.append(frame)

            result = env.execute(action, on_frame=render)
            if not result["valid"]:
                raise RuntimeError(result["reason"])
            error, _ = goal_error(result["tip_trajectory"], pos)
            final = frames[-1].copy()
            draw = ImageDraw.Draw(final, "RGBA")
            draw.rounded_rectangle((12, 50, 260, 81), radius=5, fill=(12, 20, 28, 205))
            draw.text((21, 54), f"Closest approach {100*error:.1f} cm", font=font, fill="white")
            frames.extend([final] * 15)
            print(f"trial {trial}: {100*error:.2f} cm", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=40, loop=0, optimize=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--goal", nargs="+", type=float, help="3D position or 5D (pos + cos, sin)")
    parser.add_argument("--physics", default="A", choices=["A", "tip_2g", "length_090"])
    parser.add_argument("--part", choices=("1", "manual"), default="1")
    parser.add_argument("--run", type=Path, default=DEFAULT_CFM)
    parser.add_argument("--first-valid", action="store_true")
    parser.add_argument("--planning-physics", choices=("nominal", "matched"), default="nominal")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "demo.gif")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    _start()
    torch.set_num_threads(1)
    data, training = config("dataset"), config("train")
    scales = data["train_physics"].get(args.physics)
    policy = load_policy(args.run / "checkpoint.pt") if args.part == "1" else None
    joints = training["active_joints"]
    env = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=joints,
                  settings_overrides=physics_overrides(args.physics))
    goal = args.goal
    actions, label = [MANUAL_ACTION], "manual"
    if args.part == "1":
        if goal is None:
            parser.error("--part 1 requires --goal")
        planner = None if args.first_valid else TrajectoryPlanner.from_env(
            env, matched=args.planning_physics == "matched")
        history = solve_global_cfm(env, goal, policy, seed=args.seed,
                                   first_valid=args.first_valid, planner=planner, execute=False,
                                   steps=training["initial_cfm"]["euler_steps"],
                                   proposals=training["initial_cfm"]["max_proposals"],
                                   threshold=data["threshold"])
        actions = [row["action"] for row in history if row["action"] is not None]
        label = "Part 1 global CFM"
    if not actions:
        raise RuntimeError("no valid completed rollout to render")
    if goal is None:
        result = env.execute(MANUAL_ACTION)
        goal = result["tip_trajectory"][round(0.60 * len(result["times"]))]
    replay(RopeEnv(RopeScales(*scales) if scales else RopeScales(), visual=True, active_joints=joints,
                   settings_overrides=physics_overrides(args.physics)),
           np.asarray(goal), actions, args.out, label)


if __name__ == "__main__":
    main()
