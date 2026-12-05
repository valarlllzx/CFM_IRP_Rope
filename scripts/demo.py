"""Render a hand-specified swing, a Part 1 single shot, or a Part 2 iteration."""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from envs.config import config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import goal_error
from models.policy import DynamicsScorer, load_policy
from scripts.evaluate import DEFAULT_CFM, Proxy, _start, library_start, local_limits, physics_overrides
from scripts.solve import solve_global_cfm, solve_irp_3d
from scripts.trajectory_planner import TrajectoryPlanner


MANUAL_ACTION = np.array([-0.41, -1.42, 0.72, 0.59, -1.53, 0.55, 0.67, -1.19, 0.36,
                          0.50, 0.74, 0.49])


def replay(env, goal, actions, out, label):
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
                draw.rounded_rectangle((12, 12, 400, 42), radius=5, fill=(12, 20, 28, 205))
                draw.text((21, 16), f"{label}  |  Trial {trial}/{len(actions)}  |  {data.time:.2f} s",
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
    parser.add_argument("--physics", default="A", choices=["A", "tip_2g", "length_090"])
    parser.add_argument("--part", choices=("1", "2"), default="2")
    parser.add_argument("--run", type=Path, default=DEFAULT_CFM, help="Part 1 checkpoint folder")
    parser.add_argument("--proxy", type=Path, help="Part 1 selector checkpoint")
    parser.add_argument("--unknown-length", action="store_true", help="marginalize over training lengths")
    parser.add_argument("--first-valid", action="store_true", help="Part 1 baseline without selection")
    parser.add_argument("--planning-physics", choices=("nominal", "matched"), default="nominal")
    parser.add_argument("--dynamics", type=Path, default=Path("runs/irp_3d/checkpoint.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/demo.gif"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    _start()
    torch.set_num_threads(1)
    data, training = config("dataset"), config("train")
    scales = data["train_physics"].get(args.physics)
    policy = load_policy(args.run / "checkpoint.pt") if args.part == "1" else None
    joints = policy.model.field.action_dim // 3 - 1 if policy else training["active_joints"]
    env = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=joints,
                  settings_overrides=physics_overrides(args.physics))
    goal = args.goal
    actions, label = [MANUAL_ACTION], "manual"
    if args.part == "1":
        if goal is None:
            parser.error("--part 1 requires --goal")
        options = {"unknown_length": True} if args.unknown_length else {"length": env.settings["length"]}
        if args.unknown_length and not args.proxy:
            parser.error("--unknown-length requires --proxy")
        proxy = Proxy(args.proxy, env.space.action_dim, **options) if args.proxy else None
        planner = None if proxy or args.first_valid else TrajectoryPlanner.from_env(
            env, matched=args.planning_physics == "matched")
        history = solve_global_cfm(env, goal, policy, seed=args.seed, proxy=proxy,
                                   first_valid=args.first_valid, planner=planner, execute=False,
                                   steps=training["initial_cfm"]["euler_steps"],
                                   proposals=training["initial_cfm"]["max_proposals"],
                                   threshold=data["threshold"], reset_tip=env.get_observation()["tip"])
        actions = [row["action"] for row in history if row["action"] is not None]
        print(f"Part 1 {history[0]['selection']}: {history[0]['planning_rollouts']} planning rollouts", flush=True)
        label = "Part 1 global CFM"
    elif args.part == "2":
        if goal is None:
            parser.error("--part 2 requires --goal")
        dynamics = DynamicsScorer.load(args.dynamics, local_limits(env.space.action_dim))
        history = solve_irp_3d(env, goal, dynamics, initial_action=library_start(args.physics, np.asarray(goal)),
                               trials=training["irp"]["max_trials"], seed=args.seed,
                               threshold=data["threshold"], config=training["irp"])
        actions = [row["action"] for row in history if row.get("error") is not None]
        label = "Part 2 3-D IRP"
    if not actions:
        raise RuntimeError("no valid completed rollout to render")
    if goal is None:
        result = env.execute(MANUAL_ACTION)
        goal = result["tip_trajectory"][round(0.65 * len(result["times"]))]
    replay(RopeEnv(RopeScales(*scales) if scales else RopeScales(), visual=True, active_joints=joints,
                   settings_overrides=physics_overrides(args.physics)),
           np.asarray(goal), actions, args.out, label)


if __name__ == "__main__":
    main()
