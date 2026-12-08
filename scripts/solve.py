"""Single-shot global CFM solver.

Selection is simulation-only: feasible candidates are replayed in a separate
planning environment and ranked by the four-term cost in
``scripts.trajectory_planner``.
"""

import inspect

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from envs.obstacles import ObstacleSpec
from envs.trajectory import measure, split_goal
from scripts.trajectory_planner import TrajectoryPlanner


def plans(env, action):
    try:
        env.space.plan(action)
    except ValueError:
        return False
    return True


def feasible(env, actions):
    actions = np.asarray(actions, dtype=float)
    keep = [action for action in actions if plans(env, action)]
    return np.asarray(keep, dtype=float).reshape(-1, actions.shape[-1])


def choose_action(env, policy, observation, seed, steps, proposals):
    """First-valid selection, kept for random rollouts and as a baseline."""
    if policy is None:
        actions = env.space.sample(np.random.default_rng(seed))[None]
    else:
        actions = policy.propose(observation, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    return (valid[0] if len(valid) else None), {
        "proposals": len(actions), "valid_proposals": len(valid), "selection": "first_valid"}


def _prepare_goal_batch(policy, goal, direction, proposals, seed):
    pos, goal_dir = split_goal(goal)
    if direction is None:
        direction = goal_dir
    goal_dim = getattr(policy.model, "goal_dim", 3)
    if goal_dim == 3:
        return pos, direction, pos
    if direction is not None:
        dir_arr = np.asarray(direction, dtype=float)
        if dir_arr.shape != (2,):
            raise ValueError(f"4D policy requires 2D (cos, sin) direction, got shape {dir_arr.shape}")
        goal_vec = np.r_[pos, dir_arr].astype(np.float32)
        return pos, dir_arr, goal_vec
    # 3D position-only query on a 4D policy: sample candidate arrival angles across proposals.
    rng = np.random.default_rng(seed)
    angles = np.linspace(-np.pi, np.pi, proposals, endpoint=False) + rng.uniform(-0.05, 0.05, proposals)
    rng.shuffle(angles)
    goals = np.column_stack([
        np.repeat(pos[None], proposals, axis=0),
        np.cos(angles),
        np.sin(angles),
    ]).astype(np.float32)
    return pos, None, goals


def _box_center_and_half(box):
    """Extract (center, half_extents, allow_contact_override) from supported box formats."""
    if isinstance(box, dict):
        allow_override = box.get("allow_contact")
        if "center" in box and ("half_extents" in box or "half" in box):
            center = np.asarray(box["center"], dtype=np.float32)
            half = np.asarray(box.get("half_extents", box.get("half")), dtype=np.float32)
            return center, half, allow_override
        if "p_min" in box and "p_max" in box:
            p_min = np.asarray(box["p_min"], dtype=np.float32)
            p_max = np.asarray(box["p_max"], dtype=np.float32)
            return 0.5 * (p_min + p_max), 0.5 * (p_max - p_min), allow_override
        raise ValueError(f"unsupported box dict keys: {sorted(box)}")
    if isinstance(box, (tuple, list)) and len(box) == 2:
        return np.asarray(box[0], dtype=np.float32), np.asarray(box[1], dtype=np.float32), None
    if hasattr(box, "center") and hasattr(box, "half_extents"):
        return (
            np.asarray(box.center, dtype=np.float32),
            np.asarray(box.half_extents, dtype=np.float32),
            getattr(box, "allow_contact", None),
        )
    if hasattr(box, "p_min") and hasattr(box, "p_max"):
        p_min = np.asarray(box.p_min, dtype=np.float32)
        p_max = np.asarray(box.p_max, dtype=np.float32)
        return 0.5 * (p_min + p_max), 0.5 * (p_max - p_min), getattr(box, "allow_contact", None)
    raise TypeError(f"unsupported obstacle box entry: {type(box)!r}")


def encode_obstacle_slots(boxes, goal, base_pos=(0.0, 0.0, 1.7), max_slots=4, *, allow_contact=False):
    """Encode obstacle boxes into float32 (max_slots, 11) DeepSets slot features.

    Layout per slot:
      [valid_mask, rel_base_cx, rel_base_cy, rel_base_cz, hx, hy, hz,
       rel_goal_dx, rel_goal_dy, rel_goal_dz, allow_contact]
    Padded slots are exact 0.0.
    """
    slots = np.zeros((int(max_slots), 11), dtype=np.float32)
    goal_pos = np.asarray(goal, dtype=np.float32).reshape(-1)[:3]
    base = np.asarray(base_pos, dtype=np.float32).reshape(3)
    for idx, box in enumerate(list(boxes)[:int(max_slots)]):
        center, half, allow_override = _box_center_and_half(box)
        allow_val = allow_contact if allow_override is None else allow_override
        slots[idx, 0] = 1.0
        slots[idx, 1:4] = center - base
        slots[idx, 4:7] = half
        slots[idx, 7:10] = goal_pos - center
        slots[idx, 10] = 1.0 if bool(allow_val) else 0.0
    return slots


def oracle_obstacle_boxes(obstacles, *, inflate_m=0.04, floor_snap_m=0.035):
    """Convert MuJoCo ObstacleSpec entries into (inflated) world-frame AABB dicts."""
    boxes = []
    for item in obstacles:
        spec = ObstacleSpec.from_entry(item)
        if spec.shape == "box":
            center = np.asarray(spec.pos, dtype=float)
            half = np.asarray(spec.size, dtype=float)
            if spec.euler is not None:
                rot = Rotation.from_euler("xyz", spec.euler, degrees=True).as_matrix()
                half = np.abs(rot) @ half
        elif spec.shape == "sphere":
            center = np.asarray(spec.pos, dtype=float)
            r = float(spec.size[0])
            half = np.array([r, r, r], dtype=float)
        else:
            if spec.fromto is not None:
                arr = np.asarray(spec.fromto, dtype=float)
                a, b = arr[:3], arr[3:]
                center = 0.5 * (a + b)
                delta = b - a
            else:
                center = np.asarray(spec.pos, dtype=float)
                axis = np.array([0.0, 0.0, float(spec.size[1])], dtype=float)
                if spec.euler is not None:
                    axis = Rotation.from_euler("xyz", spec.euler, degrees=True).apply(axis)
                delta = 2.0 * axis
            r = float(spec.size[0])
            d_norm = float(np.linalg.norm(delta))
            if spec.shape == "capsule" or d_norm <= 1e-12:
                half = 0.5 * np.abs(delta) + r
            else:
                u = delta / d_norm
                half = 0.5 * np.abs(delta) + r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        p_min = center - half
        p_max = center + half
        if p_min[2] <= floor_snap_m:
            p_min[2] = 0.0
        if inflate_m > 0.0:
            p_min = p_min - inflate_m
            p_min[2] = max(0.0, p_min[2])
            p_max = p_max + inflate_m
        boxes.append({
            "center": (0.5 * (p_min + p_max)).astype(np.float32),
            "half_extents": (0.5 * (p_max - p_min)).astype(np.float32),
            "p_min": p_min.astype(np.float32),
            "p_max": p_max.astype(np.float32),
        })
    return boxes


def _perceive_rgbd_boxes(env, *, rgbd_perceptor=None, max_slots=4):
    """Detect AABB obstacle boxes using envs.rgbd_perception or a caller-provided perceptor."""
    if rgbd_perceptor is not None:
        if callable(rgbd_perceptor):
            return rgbd_perceptor(env)
        for name in ("detect_boxes", "perceive", "detect", "extract_boxes", "detect_obstacles"):
            fn = getattr(rgbd_perceptor, name, None)
            if callable(fn):
                return fn(env)
        raise TypeError("rgbd_perceptor must be callable or expose perceive/detect/detect_boxes")
    try:
        from envs import rgbd_perception as rp
    except ImportError as exc:
        raise RuntimeError(
            "perception='rgbd' requires envs/rgbd_perception.py or an explicit rgbd_perceptor"
        ) from exc
    for name in ("perceive_obstacles", "detect_obstacle_boxes", "detect_obstacles", "perceive_scene_boxes"):
        fn = getattr(rp, name, None)
        if callable(fn):
            sig = inspect.signature(fn).parameters
            kwargs = {"max_slots": max_slots} if "max_slots" in sig else {}
            return fn(env, **kwargs)
    for cls_name in ("RGBDPerception", "RGBDObstaclePerception", "ObstaclePerception", "RgbdPerceptor"):
        cls = getattr(rp, cls_name, None)
        if cls is not None:
            perceptor = cls()
            for m_name in ("detect_boxes", "perceive", "detect", "extract_boxes"):
                method = getattr(perceptor, m_name, None)
                if callable(method):
                    return method(env)
    raise RuntimeError("envs.rgbd_perception exposes no recognized box detection entrypoint")


def perceive_obstacle_slots(env, goal, *, perception="rgbd", max_slots=4, allow_contact=False,
                            inflate_m=0.04, rgbd_perceptor=None):
    """Build (max_slots, 11) obstacle slot features under 'oracle' or 'rgbd' perception."""
    if perception not in ("rgbd", "oracle"):
        raise ValueError(f"unsupported perception mode: {perception}")
    base_pos = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
    if perception == "oracle":
        boxes = oracle_obstacle_boxes(getattr(env, "obstacles", ()), inflate_m=inflate_m)
    else:
        boxes = _perceive_rgbd_boxes(env, rgbd_perceptor=rgbd_perceptor, max_slots=max_slots)
    if isinstance(boxes, np.ndarray) and boxes.shape == (max_slots, 11):
        slots = boxes.astype(np.float32, copy=True)
        slots[slots[:, 0] > 0.5, 10] = 1.0 if allow_contact else 0.0
        return slots
    return encode_obstacle_slots(
        boxes, goal, base_pos=base_pos, max_slots=max_slots, allow_contact=bool(allow_contact)
    )


def _resolve_obstacle_input(env, pos, policy, obstacle, allow_contact, perception, rgbd_perceptor):
    """Resolve model obstacle conditioning tensor and effective allow_contact flag."""
    obstacle_dim = getattr(policy.model, "obstacle_dim", 0)
    if not obstacle_dim:
        return None, bool(allow_contact) if allow_contact is not None else False
    obstacle_mode = getattr(policy.model, "obstacle_mode", "flat")
    max_slots = getattr(policy.model, "obstacle_slots", 0) or 4
    base_pos = tuple(env.settings.get("base_pos", (0.0, 0.0, 1.7)))
    if obstacle is None:
        if obstacle_mode != "set":
            raise ValueError("flat obstacle_dim > 0 requires an explicit obstacle vector")
        eff_allow = bool(allow_contact) if allow_contact is not None else False
        return (
            perceive_obstacle_slots(
                env, pos, perception=perception, max_slots=max_slots,
                allow_contact=eff_allow, rgbd_perceptor=rgbd_perceptor,
            ),
            eff_allow,
        )
    if isinstance(obstacle, (np.ndarray, torch.Tensor)):
        arr = np.asarray(obstacle, dtype=np.float32)
        if obstacle_mode == "set":
            if arr.shape != (max_slots, obstacle_dim):
                raise ValueError(f"expected ({max_slots}, {obstacle_dim}) obstacle slots, got {arr.shape}")
            if allow_contact is None:
                eff_allow = bool(np.any((arr[:, 0] > 0.5) & (arr[:, 10] > 0.5)))
                return arr, eff_allow
            eff_allow = bool(allow_contact)
            out = arr.copy()
            out[out[:, 0] > 0.5, 10] = 1.0 if eff_allow else 0.0
            return out, eff_allow
        if arr.shape != (obstacle_dim,):
            raise ValueError(f"expected ({obstacle_dim},) obstacle vector, got {arr.shape}")
        return arr, bool(allow_contact) if allow_contact is not None else False
    # Sequence of ObstacleSpec, spec dicts, or pre-fitted boxes.
    if obstacle_mode != "set":
        arr = np.asarray(obstacle, dtype=np.float32)
        if arr.shape != (obstacle_dim,):
            raise ValueError(f"expected ({obstacle_dim},) obstacle vector, got {arr.shape}")
        return arr, bool(allow_contact) if allow_contact is not None else False
    eff_allow = bool(allow_contact) if allow_contact is not None else False
    items = list(obstacle)
    if items and (
        isinstance(items[0], ObstacleSpec)
        or (isinstance(items[0], dict) and ("type" in items[0] or "shape" in items[0]))
    ):
        boxes = oracle_obstacle_boxes(items)
    else:
        boxes = items
    return (
        encode_obstacle_slots(
            boxes, pos, base_pos=base_pos, max_slots=max_slots, allow_contact=eff_allow
        ),
        eff_allow,
    )


def solve_global_cfm(env, goal, policy, *, seed, steps, proposals, threshold,
                     execute=True, planner=None, first_valid=False, direction=None,
                     obstacle=None, allow_contact=None, perception="rgbd",
                     rgbd_perceptor=None):
    """Roll out feasible proposals in a planning model and execute at most one swing."""
    if sum((planner is not None, first_valid)) > 1:
        raise ValueError("choose one Part 1 planning or baseline mode")
    if planner is not None and planner.env is env:
        raise ValueError("planning must use a separate environment")
    pos, eval_dir, model_goal = _prepare_goal_batch(policy, goal, direction, proposals, seed)
    obs_input, eff_allow_contact = _resolve_obstacle_input(
        env, pos, policy, obstacle, allow_contact, perception, rgbd_perceptor
    )
    if model_goal.ndim == 2:
        # Batched multi-angle proposals for a 3D goal query.
        batch = {"goal": torch.as_tensor(model_goal, dtype=torch.float32)}
        if obs_input is not None:
            obs_tensor = torch.as_tensor(obs_input, dtype=torch.float32)
            batch["obstacle"] = obs_tensor.unsqueeze(0).expand(len(model_goal), *obs_input.shape)
        with torch.inference_mode():
            sample = policy.model.sample(
                policy.normalizer.encode(batch),
                torch.Generator().manual_seed(seed),
                steps,
            )
        actions = policy.normalizer.decode_action(sample).numpy()
    else:
        observation = {"goal": model_goal}
        if obs_input is not None:
            observation["obstacle"] = obs_input
        actions = policy.propose(observation, torch.Generator().manual_seed(seed), steps, proposals)
    valid = feasible(env, actions)
    selection = "first_valid" if first_valid else "simulation"
    stats = {"proposals": len(actions), "valid_proposals": len(valid), "selection": selection,
             "planning_rollouts": 0, "scored_rollouts": 0}
    if not len(valid):
        return [dict(stats, executed=False, error=None, action=None, reason="no feasible proposal")]
    if first_valid:
        action = valid[0]
    else:
        planner = planner or TrajectoryPlanner.from_env(env)
        choose_params = inspect.signature(planner.choose).parameters
        if "allow_contact" in choose_params:
            action, planning = planner.choose(
                valid, pos, threshold, eval_dir, allow_contact=eff_allow_contact
            )
        else:
            action, planning = planner.choose(valid, pos, threshold, eval_dir)
        stats.update(planning)
        if action is None:
            return [dict(stats, executed=False, error=None, action=None, reason="no valid planned rollout")]
    if not execute:
        return [dict(stats, executed=False, error=None, action=action, selected_only=True)]
    has_obstacles = bool(len(getattr(env, "obstacles", ())))
    env.reset(pos)
    result = env.execute(action, record_full=False, collision_substeps=has_obstacles)
    if not result["valid"]:
        return [dict(stats, executed=result["executed"], error=None, action=action,
                     reason=result.get("reason"))]
    score = measure(result, pos, threshold, direction=eval_dir)
    return [dict(stats, executed=True, action=action, error=score["distance_m"],
                 angle_error_deg=score["angle_error_deg"], speed_along_m_s=score["speed_along_m_s"],
                 speed_m_s=score["speed_m_s"],
                 success=score["success"], pos_success=score["pos_success"],
                 error_vector=score["error_vector"], trajectory=result["tip64"],
                 collision=np.asarray(result["collision"], dtype=bool).tolist(),
                 obstacle_collision=bool(result.get("obstacle_collision", False)),
                 arm_obstacle_collision=bool(result.get("arm_obstacle_collision", False)),
                 first_obstacle_contact_s=result.get("first_obstacle_contact_s"),
                 hit_time_s=float(result["times"][score["frame"]]))]
