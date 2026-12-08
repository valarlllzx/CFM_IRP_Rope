"""Simulated 4-camera RGB-D perception, point-cloud AABB fitting, and slot encoding."""

from dataclasses import dataclass
import threading

# Import NumPy before MuJoCo on Windows so its runtime DLL directory is registered.
import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from envs.obstacles import ObstacleSpec, _segment_endpoints


RGBD_CAMERAS = (
    "rgbd_front_left",
    "rgbd_front_right",
    "rgbd_rear_left",
    "rgbd_rear_right",
)
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 240
DEFAULT_FOVY = 62.0
DEFAULT_ROI_BOUNDS = ((-1.60, 1.60), (1.55, 3.10), (0.0, 2.75))
DEFAULT_MIN_DEPTH_M = 0.15
DEFAULT_MAX_DEPTH_M = 6.0
DEFAULT_BG_MARGIN_M = 0.015
DEFAULT_VOXEL_SIZE_M = 0.02
DEFAULT_OUTLIER_RADIUS_M = 0.05
DEFAULT_MIN_NEIGHBORS = 3
DEFAULT_CLUSTER_VOXEL_SIZE_M = 0.03
DEFAULT_CLUSTER_EPS_M = 0.055
DEFAULT_MIN_CLUSTER_VOXELS = 5
DEFAULT_MIN_CLUSTER_POINTS = 15
DEFAULT_MIN_CLUSTER_SPAN_M = 0.03
DEFAULT_GROUND_SNAP_M = 0.035
DEFAULT_INFLATE_M = 0.04
DEFAULT_MAX_SLOTS = 4
OBSTACLE_SLOT_DIM = 11

_HIDDEN_MOCAP_POS = np.array([0.0, 2.0, -1.0], dtype=np.float64)
_BG_LOCK = threading.Lock()
_BACKGROUND_CACHE: dict[tuple, tuple[tuple[np.ndarray, ...], tuple["CameraFrame", ...]]] = {}


@dataclass(frozen=True)
class CameraFrame:
    """Calibrated world-frame pinhole camera pose and intrinsics."""

    name: str
    pos: np.ndarray
    forward: np.ndarray
    up: np.ndarray
    right: np.ndarray
    fovy: float
    width: int
    height: int


@dataclass(frozen=True)
class ObstacleBox:
    """Axis-aligned 3D bounding box in world coordinates (meters)."""

    p_min: tuple[float, float, float]
    p_max: tuple[float, float, float]
    num_points: int = 0
    allow_contact: float | None = None

    @property
    def center(self):
        return 0.5 * (np.asarray(self.p_min, dtype=np.float64) + np.asarray(self.p_max, dtype=np.float64))

    @property
    def half_extents(self):
        return 0.5 * (np.asarray(self.p_max, dtype=np.float64) - np.asarray(self.p_min, dtype=np.float64))

    @property
    def size(self):
        return np.asarray(self.p_max, dtype=np.float64) - np.asarray(self.p_min, dtype=np.float64)

    def inflated(self, inflate_m=DEFAULT_INFLATE_M, floor_z=0.0):
        """Return a copy expanded symmetrically by inflate_m, clamped to floor_z."""
        margin = float(inflate_m)
        if margin < 0:
            raise ValueError("inflate_m must be non-negative")
        p_min = np.asarray(self.p_min, dtype=np.float64) - margin
        p_max = np.asarray(self.p_max, dtype=np.float64) + margin
        if floor_z is not None:
            p_min[2] = max(float(floor_z), float(p_min[2]))
        return ObstacleBox(
            p_min=tuple(float(v) for v in p_min),
            p_max=tuple(float(v) for v in p_max),
            num_points=self.num_points,
            allow_contact=self.allow_contact,
        )


@dataclass(frozen=True)
class PerceptionResult:
    """Intermediate and final outputs from multi-camera RGB-D perception."""

    boxes: tuple[ObstacleBox, ...]
    raw_boxes: tuple[ObstacleBox, ...]
    points: np.ndarray
    cluster_ids: np.ndarray
    depths: tuple[np.ndarray, ...]
    cameras: tuple[CameraFrame, ...]
    rgb_images: tuple[np.ndarray, ...] = ()


def _unit_vector(vec):
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("degenerate zero-length camera axis vector")
    return arr / norm


def _hide_goal_marker(model, data):
    """Temporarily move goal_marker mocap out of the workspace before rendering."""
    body_id = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "goal_marker")
    if body_id < 0:
        return None, None
    mocap_id = int(model.body_mocapid[body_id])
    if mocap_id < 0:
        return None, None
    saved = data.mocap_pos[mocap_id].copy()
    data.mocap_pos[mocap_id] = _HIDDEN_MOCAP_POS
    mj.mj_kinematics(model, data)
    return mocap_id, saved


def capture_rgbd_views(
    env,
    *,
    cameras=RGBD_CAMERAS,
    width=DEFAULT_IMAGE_WIDTH,
    height=DEFAULT_IMAGE_HEIGHT,
    include_rgb=False,
):
    """Render depth (and optional RGB) maps from fixed world-frame RGB-D cameras.

    Hides geomgroup[3] (stick_collision) and temporarily parks goal_marker
    under the ground so only static workspace geometry and obstacles are sensed.
    """
    if width > env.model.vis.global_.offwidth or height > env.model.vis.global_.offheight:
        raise ValueError(
            f"requested {width}x{height} exceeds model offscreen buffer "
            f"{env.model.vis.global_.offwidth}x{env.model.vis.global_.offheight}"
        )
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    mocap_id, saved_mocap = _hide_goal_marker(env.model, env.data)
    depths, frames, rgbs = [], [], []
    try:
        with mj.Renderer(env.model, height=height, width=width) as renderer:
            for cam_name in cameras:
                cam_id = mj.mj_name2id(env.model, mj.mjtObj.mjOBJ_CAMERA, cam_name)
                if cam_id < 0:
                    raise KeyError(f"camera '{cam_name}' not found in MuJoCo model")
                if include_rgb:
                    renderer.disable_depth_rendering()
                    renderer.update_scene(env.data, camera=cam_name, scene_option=options)
                    rgbs.append(renderer.render().copy())
                renderer.enable_depth_rendering()
                renderer.update_scene(env.data, camera=cam_name, scene_option=options)
                cam0, cam1 = renderer.scene.camera[0], renderer.scene.camera[1]
                # Cyclops midpoint between stereo eyes removes +-3.4 cm stereo x-offset.
                pos = 0.5 * (np.asarray(cam0.pos, dtype=np.float64) + np.asarray(cam1.pos, dtype=np.float64))
                fwd = _unit_vector(cam0.forward)
                up = _unit_vector(cam0.up)
                right = _unit_vector(np.cross(fwd, up))
                fovy = float(env.model.cam_fovy[cam_id])
                depths.append(renderer.render().copy())
                frames.append(CameraFrame(
                    name=cam_name,
                    pos=pos,
                    forward=fwd,
                    up=up,
                    right=right,
                    fovy=fovy,
                    width=int(width),
                    height=int(height),
                ))
    finally:
        if mocap_id is not None:
            env.data.mocap_pos[mocap_id] = saved_mocap
            mj.mj_kinematics(env.model, env.data)
    if include_rgb:
        return tuple(depths), tuple(frames), tuple(rgbs)
    return tuple(depths), tuple(frames)


def clear_background_cache():
    """Clear cached empty-scene depth maps."""
    with _BG_LOCK:
        _BACKGROUND_CACHE.clear()


def _scene_camera_signature():
    """Pose/fovy fingerprint of the RGB-D cameras, so a moved rig invalidates the cache."""
    from envs.config import ROOT

    path = ROOT / "assets/scene.xml"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ()
    return tuple(
        line.strip() for line in text.splitlines()
        if any(f'name="{name}"' in line for name in RGBD_CAMERAS)
    )


def get_empty_background(
    *,
    visual=True,
    cameras=RGBD_CAMERAS,
    width=DEFAULT_IMAGE_WIDTH,
    height=DEFAULT_IMAGE_HEIGHT,
    base_pos=None,
    home=None,
):
    """Return cached empty settled-home depth maps and camera geometry."""
    from envs.config import config
    from envs.rope_env import RopeEnv

    defaults = config("env")
    base_arr = np.asarray(defaults["base_pos"] if base_pos is None else base_pos, dtype=np.float64)
    home_arr = np.asarray(defaults["home"] if home is None else home, dtype=np.float64)
    key = (
        bool(visual),
        tuple(cameras),
        int(width),
        int(height),
        tuple(np.round(base_arr, 5)),
        tuple(np.round(home_arr, 5)),
        _scene_camera_signature(),
    )
    with _BG_LOCK:
        cached = _BACKGROUND_CACHE.get(key)
    if cached is not None:
        return cached

    overrides = {}
    if base_pos is not None:
        overrides["base_pos"] = base_arr.tolist()
    if home is not None:
        overrides["home"] = home_arr.tolist()
    bg_env = RopeEnv(visual=visual, settings_overrides=overrides or None, obstacles=())
    depths_bg, cam_frames = capture_rgbd_views(
        bg_env, cameras=cameras, width=width, height=height, include_rgb=False,
    )
    entry = (depths_bg, cam_frames)
    with _BG_LOCK:
        _BACKGROUND_CACHE[key] = entry
    return entry


def unproject_foreground_depth(
    depth_fg,
    depth_bg,
    camera,
    *,
    min_depth=DEFAULT_MIN_DEPTH_M,
    max_depth=DEFAULT_MAX_DEPTH_M,
    bg_margin=DEFAULT_BG_MARGIN_M,
):
    """Unproject background-subtracted foreground depth pixels into 3D world points."""
    mask = (depth_fg > min_depth) & (depth_fg < max_depth) & (depth_fg < depth_bg - bg_margin)
    vs, us = np.nonzero(mask)
    if not len(vs):
        return np.empty((0, 3), dtype=np.float64)
    z = depth_fg[vs, us].astype(np.float64)
    fy = 0.5 * camera.height / np.tan(0.5 * np.radians(camera.fovy))
    x_cam = ((us.astype(np.float64) + 0.5 - 0.5 * camera.width) / fy) * z
    y_cam = ((0.5 * camera.height - (vs.astype(np.float64) + 0.5)) / fy) * z
    return (
        camera.pos[None, :]
        + z[:, None] * camera.forward[None, :]
        + x_cam[:, None] * camera.right[None, :]
        + y_cam[:, None] * camera.up[None, :]
    )


def extract_foreground_points(
    depths_fg,
    depths_bg,
    cameras,
    *,
    roi_bounds=DEFAULT_ROI_BOUNDS,
    min_depth=DEFAULT_MIN_DEPTH_M,
    max_depth=DEFAULT_MAX_DEPTH_M,
    bg_margin=DEFAULT_BG_MARGIN_M,
    voxel_size=DEFAULT_VOXEL_SIZE_M,
    outlier_radius=DEFAULT_OUTLIER_RADIUS_M,
    min_neighbors=DEFAULT_MIN_NEIGHBORS,
):
    """Merge multi-camera foreground depth maps, crop to ROI, voxel-downsample, and denoise."""
    clouds = [
        unproject_foreground_depth(
            df, db, cam, min_depth=min_depth, max_depth=max_depth, bg_margin=bg_margin,
        )
        for df, db, cam in zip(depths_fg, depths_bg, cameras)
    ]
    non_empty = [pts for pts in clouds if len(pts)]
    if not non_empty:
        return np.empty((0, 3), dtype=np.float64)
    pts = np.vstack(non_empty)

    if roi_bounds is not None:
        (x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi) = roi_bounds
        roi_mask = (
            (pts[:, 0] >= x_lo) & (pts[:, 0] <= x_hi)
            & (pts[:, 1] >= y_lo) & (pts[:, 1] <= y_hi)
            & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        )
        pts = pts[roi_mask]
    if not len(pts):
        return np.empty((0, 3), dtype=np.float64)

    if voxel_size > 0:
        vox = np.floor(pts / voxel_size).astype(np.int64)
        _, uniq_idx = np.unique(vox, axis=0, return_index=True)
        pts = pts[uniq_idx]
    if len(pts) < min_neighbors:
        return np.empty((0, 3), dtype=np.float64)

    if min_neighbors > 1 and outlier_radius > 0:
        counts = cKDTree(pts).query_ball_point(pts, r=outlier_radius, return_length=True)
        pts = pts[counts >= min_neighbors]
    return pts


def _connected_voxel_components(centroids, eps):
    """Return list of connected voxel-index lists using cKDTree radius adjacency."""
    adj = cKDTree(centroids).query_ball_tree(cKDTree(centroids), r=eps)
    visited = np.zeros(len(centroids), dtype=bool)
    components = []
    for start in range(len(centroids)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nbr in adj[node]:
                if not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
        components.append(comp)
    return components


def cluster_point_cloud_aabbs(
    points,
    *,
    cluster_voxel_size=DEFAULT_CLUSTER_VOXEL_SIZE_M,
    cluster_eps=DEFAULT_CLUSTER_EPS_M,
    min_voxels=DEFAULT_MIN_CLUSTER_VOXELS,
    min_points=DEFAULT_MIN_CLUSTER_POINTS,
    min_span_m=DEFAULT_MIN_CLUSTER_SPAN_M,
    ground_snap_m=DEFAULT_GROUND_SNAP_M,
    inflate_m=DEFAULT_INFLATE_M,
    max_k=DEFAULT_MAX_SLOTS,
    allow_contact=None,
    return_details=False,
):
    """Cluster denoised 3D points and fit ground-snapped, safety-inflated AABBs."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < min_points:
        empty_ids = np.full(len(pts), -1, dtype=np.int64)
        return ([], [], empty_ids) if return_details else []

    vox = np.floor(pts / cluster_voxel_size).astype(np.int64)
    unique_vox, inv = np.unique(vox, axis=0, return_inverse=True)
    centroids = np.zeros((len(unique_vox), 3), dtype=np.float64)
    np.add.at(centroids, inv, pts)
    centroids /= np.bincount(inv)[:, None]

    components = _connected_voxel_components(centroids, cluster_eps)
    candidates = []
    for comp in components:
        if len(comp) < min_voxels:
            continue
        vox_mask = np.zeros(len(unique_vox), dtype=bool)
        vox_mask[comp] = True
        pt_mask = vox_mask[inv]
        cpts = pts[pt_mask]
        if len(cpts) < min_points:
            continue
        p_min = cpts.min(axis=0)
        p_max = cpts.max(axis=0)
        if float(np.max(p_max - p_min)) < min_span_m:
            continue
        if ground_snap_m > 0 and p_min[2] <= ground_snap_m:
            p_min[2] = 0.0
        raw_box = ObstacleBox(
            p_min=tuple(float(v) for v in p_min),
            p_max=tuple(float(v) for v in p_max),
            num_points=int(len(cpts)),
            allow_contact=None if allow_contact is None else float(allow_contact),
        )
        candidates.append((raw_box, pt_mask))

    candidates.sort(key=lambda item: -item[0].num_points)
    if max_k is not None:
        candidates = candidates[:max_k]

    raw_boxes = [item[0] for item in candidates]
    boxes = [box.inflated(inflate_m, floor_z=0.0) if inflate_m > 0 else box for box in raw_boxes]
    if not return_details:
        return boxes

    cluster_ids = np.full(len(pts), -1, dtype=np.int64)
    for cid, (_, pt_mask) in enumerate(candidates):
        cluster_ids[pt_mask] = cid
    return boxes, raw_boxes, cluster_ids


def perceive_scene(
    env,
    *,
    cameras=RGBD_CAMERAS,
    width=DEFAULT_IMAGE_WIDTH,
    height=DEFAULT_IMAGE_HEIGHT,
    background=None,
    roi_bounds=DEFAULT_ROI_BOUNDS,
    inflate_m=DEFAULT_INFLATE_M,
    max_slots=DEFAULT_MAX_SLOTS,
    allow_contact=None,
    include_rgb=False,
):
    """Run full 4-camera RGB-D depth sensing, clustering, and inflated AABB fitting."""
    if include_rgb:
        depths_fg, cam_frames, rgbs = capture_rgbd_views(
            env, cameras=cameras, width=width, height=height, include_rgb=True,
        )
    else:
        depths_fg, cam_frames = capture_rgbd_views(
            env, cameras=cameras, width=width, height=height, include_rgb=False,
        )
        rgbs = ()

    if background is None:
        depths_bg, _ = get_empty_background(
            visual=True,
            cameras=cameras,
            width=width,
            height=height,
            base_pos=env.settings.get("base_pos"),
            home=env.settings.get("home"),
        )
    else:
        depths_bg = background

    points = extract_foreground_points(
        depths_fg, depths_bg, cam_frames, roi_bounds=roi_bounds,
    )
    boxes, raw_boxes, cluster_ids = cluster_point_cloud_aabbs(
        points,
        inflate_m=inflate_m,
        max_k=max_slots,
        allow_contact=allow_contact,
        return_details=True,
    )
    return PerceptionResult(
        boxes=tuple(boxes),
        raw_boxes=tuple(raw_boxes),
        points=points,
        cluster_ids=cluster_ids,
        depths=depths_fg,
        cameras=cam_frames,
        rgb_images=rgbs,
    )


def detect_obstacle_boxes(
    env,
    *,
    inflate_m=DEFAULT_INFLATE_M,
    max_slots=DEFAULT_MAX_SLOTS,
    allow_contact=None,
    background=None,
    roi_bounds=DEFAULT_ROI_BOUNDS,
):
    """Detect obstacle AABBs from simulated 4-camera RGB-D views of ``env``."""
    result = perceive_scene(
        env,
        background=background,
        roi_bounds=roi_bounds,
        inflate_m=inflate_m,
        max_slots=max_slots,
        allow_contact=allow_contact,
        include_rgb=False,
    )
    return list(result.boxes)


def obstacle_spec_to_box(entry, *, inflate_m=0.0, allow_contact=0.0):
    """Convert an ObstacleSpec/dict/tuple obstacle to its world-frame AABB."""
    spec = ObstacleSpec.from_entry(entry)
    if spec.shape == "sphere":
        center = np.asarray(spec.pos, dtype=np.float64)
        r = float(spec.size[0])
        p_min, p_max = center - r, center + r
    elif spec.shape == "box":
        center = np.asarray(spec.pos, dtype=np.float64)
        half = np.asarray(spec.size, dtype=np.float64)
        if spec.euler is None:
            p_min, p_max = center - half, center + half
        else:
            signs = np.array(
                [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
                dtype=np.float64,
            )
            corners = Rotation.from_euler("xyz", spec.euler, degrees=True).apply(signs * half) + center
            p_min, p_max = corners.min(axis=0), corners.max(axis=0)
    else:
        a, b = _segment_endpoints(spec)
        r = float(spec.size[0])
        if spec.shape == "capsule":
            p_min = np.minimum(a, b) - r
            p_max = np.maximum(a, b) + r
        else:
            ab = b - a
            ab_norm = float(np.linalg.norm(ab))
            if ab_norm <= 1e-12:
                p_min, p_max = a - r, a + r
            else:
                u = ab / ab_norm
                ext = r * np.sqrt(np.maximum(0.0, 1.0 - u * u))
                p_min = np.minimum(a, b) - ext
                p_max = np.maximum(a, b) + ext
    box = ObstacleBox(
        p_min=tuple(float(v) for v in p_min),
        p_max=tuple(float(v) for v in p_max),
        allow_contact=float(allow_contact),
    )
    return box.inflated(inflate_m, floor_z=0.0) if inflate_m > 0 else box


def obstacle_specs_to_boxes(obstacles, *, inflate_m=DEFAULT_INFLATE_M, allow_contact=0.0):
    """Convert a sequence of ObstacleSpec entries into (optionally inflated) ObstacleBoxes."""
    obs_list = list(obstacles)
    scalar_flag = np.ndim(allow_contact) == 0
    if not scalar_flag and len(allow_contact) != len(obs_list):
        raise ValueError("allow_contact sequence length must match obstacles length")
    return [
        obstacle_spec_to_box(
            obs,
            inflate_m=inflate_m,
            allow_contact=float(allow_contact if scalar_flag else allow_contact[idx]),
        )
        for idx, obs in enumerate(obs_list)
    ]


def _unpack_box_bounds(box):
    """Extract (p_min, p_max, box_allow_contact) from ObstacleBox, tuple, dict, or ObstacleSpec."""
    if isinstance(box, ObstacleBox):
        flag = None if box.allow_contact is None else float(box.allow_contact)
        return np.asarray(box.p_min, dtype=np.float64), np.asarray(box.p_max, dtype=np.float64), flag
    if isinstance(box, ObstacleSpec):
        converted = obstacle_spec_to_box(box, inflate_m=0.0)
        return np.asarray(converted.p_min, dtype=np.float64), np.asarray(converted.p_max, dtype=np.float64), None
    if isinstance(box, dict):
        raw_flag = box.get("allow_contact")
        flag = None if raw_flag is None else float(raw_flag)
        if "p_min" in box and "p_max" in box:
            return np.asarray(box["p_min"], dtype=np.float64), np.asarray(box["p_max"], dtype=np.float64), flag
        if "min" in box and "max" in box:
            return np.asarray(box["min"], dtype=np.float64), np.asarray(box["max"], dtype=np.float64), flag
        if "center" in box and "half_extents" in box:
            c = np.asarray(box["center"], dtype=np.float64)
            h = np.asarray(box["half_extents"], dtype=np.float64)
            return c - h, c + h, flag
        if "pos" in box and "size" in box:
            converted = obstacle_spec_to_box(box, inflate_m=0.0, allow_contact=0.0 if flag is None else flag)
            return np.asarray(converted.p_min, dtype=np.float64), np.asarray(converted.p_max, dtype=np.float64), flag
        raise ValueError(f"unrecognized box dictionary keys: {sorted(box)}")
    arr = np.asarray(box, dtype=np.float64)
    if arr.shape == (2, 3):
        return arr[0], arr[1], None
    raise ValueError(f"unsupported box representation: {type(box).__name__}")


def encode_obstacle_slots(
    boxes,
    goal,
    base_pos=(0.0, 0.0, 1.7),
    max_slots=DEFAULT_MAX_SLOTS,
    allow_contact=None,
):
    """Encode up to ``max_slots`` obstacle AABBs into float32 ``(max_slots, 11)`` features.

    Columns per slot:
      ``[valid_mask, rel_base_cx, rel_base_cy, rel_base_cz, hx, hy, hz,``
      `` rel_goal_dx, rel_goal_dy, rel_goal_dz, allow_contact]``
    Unused slots are padded with exact zeros.
    """
    if int(max_slots) <= 0:
        raise ValueError("max_slots must be positive")
    slots = np.zeros((int(max_slots), OBSTACLE_SLOT_DIM), dtype=np.float32)
    if boxes is None:
        return slots
    box_list = list(boxes)
    if not box_list:
        return slots

    goal_arr = np.asarray(goal, dtype=np.float64).reshape(-1)
    if goal_arr.size < 3 or not np.isfinite(goal_arr[:3]).all():
        raise ValueError("goal must provide at least 3 finite XYZ coordinates")
    goal_xyz = goal_arr[:3]
    base_xyz = np.asarray(base_pos, dtype=np.float64).reshape(3)

    if allow_contact is not None and np.ndim(allow_contact) != 0:
        allow_seq = list(allow_contact)
        if len(allow_seq) != len(box_list):
            raise ValueError("allow_contact sequence length must match boxes length")
    else:
        allow_seq = None

    for idx, box in enumerate(box_list[: int(max_slots)]):
        p_min, p_max, box_flag = _unpack_box_bounds(box)
        p_min = np.asarray(p_min, dtype=np.float64).reshape(3)
        p_max = np.asarray(p_max, dtype=np.float64).reshape(3)
        if np.any(p_max < p_min - 1e-9):
            raise ValueError(f"box {idx} has p_max < p_min: {p_min} vs {p_max}")
        p_max = np.maximum(p_max, p_min)
        center = 0.5 * (p_min + p_max)
        half = 0.5 * (p_max - p_min)
        rel_base = center - base_xyz
        rel_goal = goal_xyz - center
        if allow_seq is not None:
            flag = float(allow_seq[idx])
        elif allow_contact is not None:
            flag = float(allow_contact)
        else:
            flag = 0.0 if box_flag is None else float(box_flag)
        slots[idx, 0] = 1.0
        slots[idx, 1:4] = rel_base
        slots[idx, 4:7] = half
        slots[idx, 7:10] = rel_goal
        slots[idx, 10] = flag
    return slots


def perceive_obstacle_slots(
    env,
    goal,
    *,
    base_pos=None,
    max_slots=DEFAULT_MAX_SLOTS,
    inflate_m=DEFAULT_INFLATE_M,
    allow_contact=0.0,
    background=None,
    roi_bounds=DEFAULT_ROI_BOUNDS,
):
    """Run RGB-D obstacle detection on ``env`` and encode ``(max_slots, 11)`` features."""
    boxes = detect_obstacle_boxes(
        env,
        inflate_m=inflate_m,
        max_slots=max_slots,
        allow_contact=allow_contact,
        background=background,
        roi_bounds=roi_bounds,
    )
    resolved_base = env.settings.get("base_pos", (0.0, 0.0, 1.7)) if base_pos is None else base_pos
    return encode_obstacle_slots(boxes, goal, base_pos=resolved_base, max_slots=max_slots)
