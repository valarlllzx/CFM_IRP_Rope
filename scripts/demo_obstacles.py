"""Render dual-view GIFs and an overview figure demonstrating all obstacle scene classes."""

import argparse
from pathlib import Path

# Import NumPy before MuJoCo on Windows so its runtime DLL directory is registered.
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw, ImageFont

from envs.config import RUNS_DIR, config
from envs.obstacles import (
    ROBOT_MOTION_RADIUS_M,
    load_obstacle_scenes,
    rope_obstacle_clearance,
    scene_min_base_distance,
    trajectory_robot_clearance,
)
from envs.rope_env import RopeEnv
from envs.trajectory import tip_speed
from scripts.render_results import project, save
from scripts.trajectory_planner import rope_curvature


def _cjk_font(size):
    for candidate in (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("arial.ttf"),
    ):
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def _render_pane(renderer, data, camera, options, verts, trail, goal_pos, fovy,
                 width, height, tag):
    renderer.update_scene(data, camera=camera, scene_option=options)
    glcam = renderer.scene.camera[0]
    trail.append(project(verts[-1], camera.lookat, glcam.forward, glcam.up,
                         camera.distance, width, height, fovy))
    img = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(img, "RGBA")
    centerline = [
        project(pt, camera.lookat, glcam.forward, glcam.up, camera.distance, width, height, fovy)
        for pt in verts
    ]
    for i in range(1, len(centerline)):
        if centerline[i - 1] and centerline[i]:
            draw.line([centerline[i - 1], centerline[i]], fill=(255, 122, 36, 235), width=4)
    pts = [p for p in trail if p is not None]
    for i in range(1, len(pts)):
        alpha = int(80 + 175 * i / max(len(pts) - 1, 1))
        draw.line([pts[i - 1], pts[i]], fill=(255, 235, 150, alpha), width=3)
    if pts:
        tx, ty = pts[-1]
        draw.ellipse((tx - 4, ty - 4, tx + 4, ty + 4), fill=(255, 245, 195, 255))
    gp = project(goal_pos, camera.lookat, glcam.forward, glcam.up, camera.distance, width, height, fovy)
    if gp is not None:
        gx, gy = gp
        draw.ellipse((gx - 10, gy - 10, gx + 10, gy + 10), outline=(90, 255, 140, 255), width=2)
    draw.rounded_rectangle((10, height - 34, 175, height - 10), radius=5, fill=(10, 18, 26, 200))
    draw.text((18, height - 31), tag, font=_cjk_font(14), fill=(210, 228, 242))
    return img


def render_scene_demo(scene, width=540, height=420, stride=3):
    """Simulate one obstacle scene and render synchronized side + forward-facing views."""
    base_pos = config("env").get("base_pos", [0.0, 0.0, 1.7])
    min_base_r = scene_min_base_distance(scene.obstacles, base_pos)
    env = RopeEnv(visual=True, obstacles=scene.obstacles)
    goal_pos = np.asarray(scene.goal, dtype=float)
    action = np.asarray(scene.action, dtype=float)

    # First run full collision-substep pass for exact timing, robot clearance, and strike instant.
    env.reset(goal_pos)
    audit_res = env.execute(action, record_full=True, collision_substeps=True)
    if not audit_res["valid"]:
        raise RuntimeError(f"scene '{scene.name}' rollout failed: {audit_res.get('reason')}")
    dists = np.linalg.norm(audit_res["tip_trajectory"] - goal_pos, axis=1)
    hit_tick = int(np.argmin(dists))
    hit_dist_cm = 100.0 * float(dists[hit_tick])
    arm_clr = trajectory_robot_clearance(env, audit_res["joint_trajectory"][:, :5])
    rope_clr = rope_obstacle_clearance(scene.obstacles, audit_res["rope_trajectory"][::2])
    first_obs_s = audit_res["first_obstacle_contact_s"]
    curv = rope_curvature(audit_res["rope_trajectory"])
    period = float(audit_res["times"][1] - audit_res["times"][0])
    v_hit = tip_speed(audit_res["tip_trajectory"], hit_tick, period)
    v_peak = float(np.max(np.linalg.norm(np.diff(audit_res["tip_trajectory"], axis=0), axis=1)) / period)

    side_cam = mj.MjvCamera()
    side_cam.type = mj.mjtCamera.mjCAMERA_FREE
    side_cam.lookat[:] = scene.camera.get("lookat", [0.0, 1.30, 1.45])
    side_cam.distance = float(scene.camera.get("distance", 3.20))
    side_cam.azimuth = float(scene.camera.get("azimuth", 18.0))
    side_cam.elevation = float(scene.camera.get("elevation", -10.0))

    front_cam = mj.MjvCamera()
    front_cam.type = mj.mjtCamera.mjCAMERA_FREE
    front_cam.lookat[:] = scene.camera.get("front_lookat", [0.30 * float(goal_pos[0]), 2.14, 1.45])
    front_cam.distance = float(scene.camera.get("front_distance", 1.78))
    front_cam.azimuth = float(scene.camera.get("front_azimuth", 75.0))
    front_cam.elevation = float(scene.camera.get("front_elevation", -10.0))
    front_label = str(scene.camera.get("front_label", "Front +Y View (前向俯视)"))

    options = mj.MjvOption()
    options.geomgroup[3] = 0
    fovy = float(env.model.vis.global_.fovy)
    title_font = _cjk_font(18)
    sub_font = _cjk_font(14)

    frames = []
    strike_frame = None
    best_strike_diff = 10**9
    side_trail, front_trail = [], []

    with mj.Renderer(env.model, height=height, width=width) as renderer:
        env.reset(goal_pos)

        def on_frame(data, tick):
            nonlocal strike_frame, best_strike_diff
            if tick % stride and abs(tick - hit_tick) > 0:
                return
            verts = data.flexvert_xpos[env.rope_vertices]
            left = _render_pane(renderer, data, side_cam, options, verts, side_trail,
                                goal_pos, fovy, width, height, "Side View (侧面视角)")
            right = _render_pane(renderer, data, front_cam, options, verts, front_trail,
                                 goal_pos, fovy, width, height, front_label)
            canvas = Image.new("RGB", (2 * width, height + 72), (12, 18, 24))
            canvas.paste(left, (0, 72))
            canvas.paste(right, (width, 72))
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw.line([(width, 72), (width, height + 72)], fill=(52, 68, 84, 255), width=2)
            draw.text((16, 10), scene.title, font=title_font, fill=(245, 248, 252))
            if first_obs_s is not None:
                if data.time >= first_obs_s - 1e-6:
                    status = f"OBS HIT @ {first_obs_s:.2f}s -> {hit_dist_cm:.2f}cm v={v_hit:.1f}m/s | t={data.time:.2f}s"
                    badge_col = (205, 88, 36, 235)
                else:
                    status = f"APPROACHING OBS | {hit_dist_cm:.2f}cm v={v_hit:.1f}m/s | t={data.time:.2f}s"
                    badge_col = (40, 70, 95, 235)
            else:
                status = (f"CLEAR clr={100*rope_clr:.0f}cm dist={hit_dist_cm:.1f}cm "
                          f"curv={curv:.2f} v={v_hit:.1f}m/s t={data.time:.2f}s")
                badge_col = (20, 105, 65, 235)

            safety_text = (f"obs >= {min_base_r:.2f}m (> {ROBOT_MOTION_RADIUS_M:.2f}m limit) | "
                           f"arm clr {arm_clr:.2f}m | arm_hit={audit_res['arm_obstacle_collision']}")
            draw.text((16, 40), safety_text, font=sub_font, fill=(170, 212, 235))
            draw.rounded_rectangle((2 * width - 485, 12, 2 * width - 14, 58), radius=6, fill=badge_col)
            draw.text((2 * width - 472, 25), status, font=sub_font, fill=(255, 255, 255))

            if abs(tick - hit_tick) < best_strike_diff:
                best_strike_diff = abs(tick - hit_tick)
                strike_frame = canvas.copy()
            if tick % stride == 0:
                frames.append(canvas)

        env.execute(action, on_frame=on_frame, record_full=False, record_rope=True)

    frames.extend([frames[-1].copy()] * 14)
    summary = {
        "name": scene.name,
        "category": scene.category,
        "min_base_r_m": min_base_r,
        "dyn_arm_clearance_m": arm_clr,
        "rope_clearance_m": rope_clr,
        "dist_cm": hit_dist_cm,
        "hit_time_s": float(audit_res["times"][hit_tick]),
        "obstacle_collision": bool(audit_res["obstacle_collision"]),
        "first_obstacle_contact_s": first_obs_s,
        "arm_obstacle_collision": bool(audit_res["arm_obstacle_collision"]),
        "curvature_m_inv": curv,
        "v_hit_m_s": v_hit,
        "v_peak_m_s": v_peak,
    }
    return frames, strike_frame, summary


def build_overview_grid(cards, out_path):
    """Combine per-scene strike keyframes into a 2x3 overview figure."""
    if not cards:
        return
    cols = 3
    rows = (len(cards) + cols - 1) // cols
    cell_w, cell_h = cards[0].size
    grid = Image.new("RGB", (cols * cell_w, rows * cell_h), (10, 15, 20))
    for idx, card in enumerate(cards):
        r, c = divmod(idx, cols)
        grid.paste(card, (c * cell_w, r * cell_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)
    print(f"wrote {out_path} ({grid.width}x{grid.height})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", help="subset of scene names (default all)")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "figures/obstacles")
    parser.add_argument("--width", type=int, default=560)
    parser.add_argument("--height", type=int, default=420)
    args = parser.parse_args()

    scenes = load_obstacle_scenes()
    selected = list(scenes.values()) if not args.scenes else [scenes[name] for name in args.scenes]
    montage, strike_cards = [], []
    for scene in selected:
        frames, strike_frame, summary = render_scene_demo(
            scene, width=args.width, height=args.height,
        )
        print(
            f"{summary['name']}: base_r={summary['min_base_r_m']:.3f}m, "
            f"arm_clr={summary['dyn_arm_clearance_m']:.3f}m, "
            f"dist={summary['dist_cm']:.2f}cm @ {summary['hit_time_s']:.2f}s, "
            f"obs_hit={summary['obstacle_collision']} (first={summary['first_obstacle_contact_s']}), "
            f"curv={summary['curvature_m_inv']:.2f}m^-1, v_hit={summary['v_hit_m_s']:.2f}m/s, "
            f"v_peak={summary['v_peak_m_s']:.2f}m/s",
            flush=True,
        )
        save(frames, args.out / f"{scene.name}.gif")
        montage.extend(frames)
        if strike_frame is not None:
            strike_cards.append(strike_frame)
    if len(selected) > 1:
        save(montage, args.out / "all_obstacles.gif")
        build_overview_grid(strike_cards, args.out / "overview_grid.png")


if __name__ == "__main__":
    main()
