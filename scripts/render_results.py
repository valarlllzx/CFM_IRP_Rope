"""Render the swings that an evaluation run actually executed.

Reads ``*_trials.json.gz`` from an evaluation output directory and replays the
exact action recorded for each goal, displaying the wall-mounted UR5e, 0.65 m
stick, flexible 1.0 m rope, tip trail, and 4D target + arrival direction.
"""

import argparse
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from envs.config import RUNS_DIR, config
from envs.rope_env import RopeEnv, RopeScales
from envs.trajectory import direction_from_2d, split_goal
from scripts.evaluate import physics_overrides
from scripts.trajectory_planner import rope_curvature


def load_trials(source, name):
    with gzip.open(source / f"{name}_trials.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)


def pick(rows, count, method):
    """Choose goals spanning the error range: best, middle and worst."""
    scored = []
    for row in rows:
        trial = row["methods"].get(method)
        if not trial:
            continue
        first = trial[0]
        if first.get("action") is None or first.get("error") is None:
            continue
        scored.append((first["error"], row["goal_id"], row))
    if not scored:
        return []
    scored.sort()
    if count >= len(scored):
        return scored
    indices = np.linspace(0, len(scored) - 1, count).round().astype(int)
    return [scored[i] for i in indices]


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def project(point, lookat, forward, up, distance, width, height, fovy):
    offset = np.asarray(point, dtype=float) - np.asarray(lookat, dtype=float)
    forward = np.asarray(forward, dtype=float)
    up = np.asarray(up, dtype=float)
    right = np.cross(forward, up)
    depth = float(distance) + float(offset @ forward)
    if depth <= 1e-6:
        return None
    focal = 0.5 * height / np.tan(0.5 * np.radians(fovy))
    return (width / 2 + focal * float(offset @ right) / depth,
            height / 2 - focal * float(offset @ up) / depth)


def render_swing(env, goal, action, header, footer, threshold, width, height, stride=3):
    pos, dir_2d = split_goal(goal)
    dir_3d = direction_from_2d(pos, dir_2d) if dir_2d is not None else None
    frames = []
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    small = font(16)
    big = font(21)
    fovy = float(env.model.vis.global_.fovy)
    trail = []
    with mj.Renderer(env.model, height=height, width=width) as renderer:
        env.reset(pos)
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        lookat = np.array([0.0, 1.10, 1.45])
        camera.lookat[:] = lookat
        camera.distance = 3.20
        camera.azimuth = 18.0
        camera.elevation = -10.0

        def pixel(point, glcam):
            return project(point, lookat, glcam.forward, glcam.up, camera.distance,
                           width, height, fovy)

        def draw_on(data, tick):
            if tick % stride:
                return
            renderer.update_scene(data, camera=camera, scene_option=options)
            glcam = renderer.scene.camera[0]
            verts = data.flexvert_xpos[env.rope_vertices]
            trail.append(pixel(verts[-1], glcam))
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image, "RGBA")
            centerline = [pixel(pt, glcam) for pt in verts]
            for index in range(1, len(centerline)):
                if centerline[index - 1] and centerline[index]:
                    draw.line([centerline[index - 1], centerline[index]],
                              fill=(255, 122, 36, 235), width=4)
            points = [point for point in trail if point is not None]
            for index in range(1, len(points)):
                alpha = int(85 + 170 * index / max(len(points) - 1, 1))
                draw.line([points[index - 1], points[index]], fill=(255, 235, 150, alpha), width=3)
            if points:
                tx, ty = points[-1]
                draw.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=(255, 245, 190, 255))
            goal_pixel = pixel(pos, glcam)
            if goal_pixel is not None:
                gx, gy = goal_pixel
                draw.ellipse((gx - 9, gy - 9, gx + 9, gy + 9), outline=(90, 255, 140, 255), width=2)
                if dir_3d is not None:
                    tip_pixel = pixel(pos + 0.22 * dir_3d, glcam)
                    if tip_pixel is not None:
                        draw.line([(gx, gy), tip_pixel], fill=(90, 255, 140, 255), width=3)
                        draw.ellipse((tip_pixel[0] - 3, tip_pixel[1] - 3,
                                      tip_pixel[0] + 3, tip_pixel[1] + 3), fill=(90, 255, 140, 255))
            draw.rounded_rectangle((10, 10, 560, 42), radius=6, fill=(10, 18, 26, 215))
            draw.text((18, 14), header, font=small, fill="white")
            draw.rounded_rectangle((10, 48, 560, 80), radius=6, fill=(10, 18, 26, 215))
            draw.text((18, 52), footer.format(time=data.time), font=small, fill=(190, 220, 240))
            frames.append(image)

        result = env.execute(action, on_frame=draw_on, record_full=False, record_rope=True)
    if not result["valid"]:
        return None, None
    error = float(np.linalg.norm(result["tip_trajectory"] - pos, axis=1).min())
    curv = rope_curvature(result["rope_trajectory"])
    final = frames[-1].copy()
    draw = ImageDraw.Draw(final, "RGBA")
    hit = error <= threshold
    draw.rounded_rectangle((10, height - 54, 540, height - 12), radius=6,
                           fill=(16, 70, 40, 225) if hit else (78, 28, 30, 225))
    draw.text((20, height - 47),
              f"{'HIT' if hit else 'MISS'}  dist {100*error:5.2f} cm  |  curv {curv:4.2f} m^-1",
              font=big, fill="white")
    frames.extend([final] * 12)
    return frames, error


def save(frames, path, duration=45):
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration,
                   loop=0, optimize=False)
    print(f"wrote {path} ({len(frames)} frames)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=RUNS_DIR / "evaluation")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "figures")
    parser.add_argument("--physics", nargs="+", default=["A", "tip_2g", "length_090"])
    parser.add_argument("--per-physics", type=int, default=3)
    parser.add_argument("--method", default="initial_simulation")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--montage", action="store_true")
    args = parser.parse_args()

    data = config("dataset")
    threshold = data["threshold"]
    montage = []
    for name in args.physics:
        rows = load_trials(args.source, name)
        chosen = pick(rows, args.per_physics, args.method)
        if not chosen:
            print(f"{name}: no executed swings in {args.source}", flush=True)
            continue
        scales = data["train_physics"].get(name) or data["test_physics"].get(name)
        env = RopeEnv(RopeScales(*scales) if scales else RopeScales(), active_joints=5,
                      visual=True, settings_overrides=physics_overrides(name))
        frames_all = []
        for error, goal_id, row in chosen:
            first = row["methods"][args.method][0]
            goal = np.asarray(row["goal"])
            ang = first.get("angle_error_deg", 0.0)
            spd = first.get("speed_along_m_s", 0.0)
            header = f"{name}  |  goal {goal_id}  |  4D CFM + TRACE planner"
            footer = f"dist {100*error:4.1f} cm  |  ang {ang:4.1f} deg  |  v {spd:4.2f} m/s  |  t={{time:.2f}}s"
            frames, measured = render_swing(
                env, goal, np.asarray(first["action"]), header, footer,
                threshold, args.width, args.height)
            if frames is None:
                print(f"  goal {goal_id}: replay invalid, skipped", flush=True)
                continue
            print(f"  goal {goal_id}: recorded {100*error:.2f} cm, replay {100*measured:.2f} cm", flush=True)
            frames_all.extend(frames)
            montage.extend(frames)
        if frames_all:
            save(frames_all, args.out / f"{name}.gif")
    if args.montage and montage:
        save(montage, args.out / "all_conditions.gif")


if __name__ == "__main__":
    main()
