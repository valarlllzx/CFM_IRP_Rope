"""Headless MuJoCo rollout and whole-integrator reset."""

from dataclasses import asdict, dataclass
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from envs.config import ROOT, config
from envs.robot_controller import JOINTS, RobotController
from envs.trajectory import ActionSpace, resample


BAD_WARNINGS = np.array([int(warning) for warning in (
    mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL,
    mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADCTRL,
    mj.mjtWarning.mjWARN_CONTACTFULL, mj.mjtWarning.mjWARN_CNSTRFULL)])


@dataclass(frozen=True)
class RopeScales:
    """Multipliers for rope mass, Young's modulus (bend), shear (twist), and damping."""

    mass: float = 1
    bend: float = 1
    twist: float = 1
    damping: float = 1


def _values(values):
    return " ".join(str(value) for value in values)


def build_model(settings, scales, visual=False, active_joints=5, obstacles=()):
    root = ET.parse(ROOT / "assets/scene.xml").getroot()
    arm = ET.parse(ROOT / "assets/ur5e/ur5e.xml").getroot()
    arm.find("compiler").set("meshdir", (ROOT / "assets/ur5e/assets").as_posix())
    for tag in ("compiler", "default", "asset", "actuator"):
        root.append(arm.find(tag))
    base = arm.find("worldbody/body")
    base_pos = settings.get("base_pos", [0.0, 0.0, settings.get("base_height", 1.7)])
    base_euler = settings.get("base_euler_deg", [-90.0, 0.0, 0.0])
    base.set("pos", _values(base_pos))
    base_quat = np.roll(Rotation.from_euler("xyz", base_euler, degrees=True).as_quat(), 1)
    base.set("quat", _values(base_quat))
    root.find("worldbody").append(base)
    if base_euler[0] == -90 and abs(base_pos[1]) < 1e-6:
        ET.SubElement(root.find("worldbody"), "geom", name="wall", type="box",
                      size="2.0 0.05 1.5", pos="0 -0.055 1.5",
                      rgba="0.24 0.27 0.31 1", contype="1", conaffinity="1")
    elif visual and base_pos[2] > 0:
        height = base_pos[2] / 2
        ET.SubElement(root.find("worldbody"), "geom", name="pedestal", type="cylinder",
                      size=f"0.105 {height}", pos=f"0 0 {height}",
                      rgba="0.29 0.33 0.38 1", contype="0", conaffinity="0")
    # Part 1 reserves obstacle slots. Each entry is (radius, position) in metres.
    for index, (radius, position) in enumerate(obstacles):
        ET.SubElement(root.find("worldbody"), "geom", name=f"obstacle_{index}", type="sphere",
                      size=f"{radius}", pos=_values(position), rgba="0.85 0.45 0.20 1",
                      contype="1", conaffinity="1")
    root.find("option").attrib.update(timestep=str(settings["dt"]), gravity=f'0 0 -{settings["gravity"]}')
    for body in base.iter("body"):
        body.set("gravcomp", "1")
        if not visual:
            for geom in list(body.findall("geom")):
                if geom.get("mesh"):
                    body.remove(geom)
    if not visual:
        root.remove(root.find("asset"))
    for actuator in root.find("actuator"):
        if actuator.get("joint") in JOINTS[:3]:
            actuator.attrib.update(gainprm="1600", biasprm="0 -1600 -48")
        elif actuator.get("joint") in JOINTS[3:active_joints]:
            actuator.attrib.update(gainprm="450", biasprm="0 -450 -15")
    flange = base.find(".//body[@name='wrist_3_link']")
    tcp = flange.find("site")
    flange_y = 0.10
    stick_length = float(settings.get("stick_length", 0.0))
    stick_radius = float(settings.get("stick_radius", 0.010))
    stick_mass = float(settings.get("stick_mass", 0.05))
    tip_y = flange_y + stick_length if stick_length > 0 else 0.115
    if stick_length > 0:
        ET.SubElement(flange, "geom", name="stick_visual", type="capsule",
                      fromto=f"0 {flange_y} 0 0 {tip_y} 0", size=str(stick_radius),
                      mass=str(stick_mass), rgba="0.12 0.13 0.15 1", contype="0", conaffinity="0")
        col_end = max(flange_y + 0.02, tip_y - 0.03)
        ET.SubElement(flange, "geom", name="stick_collision", type="capsule",
                      fromto=f"0 {flange_y} 0 0 {col_end} 0", size=str(stick_radius),
                      mass="0", contype="1", conaffinity="1", group="3")
    tcp.attrib.update(pos=f"0 {tip_y} 0", name="tcp")
    pin_ids = str(settings.get("pin", "0 1"))
    pinned_count = len(pin_ids.split())
    if pinned_count >= 2:
        # Align mount +X with wrist_3_link +Y (the stick axis) so the root tangent stays clamped.
        quat = np.roll(Rotation.from_euler("z", 90, degrees=True).as_quat(), 1)
    else:
        plain = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(plain)
        data.qpos[:6] = settings["home"]
        mj.mj_kinematics(plain, data)
        local = data.body("wrist_3_link").xmat.reshape(3, 3)
        down_frame = Rotation.from_euler("y", 90, degrees=True).as_matrix()
        quat = np.roll(Rotation.from_matrix(local.T @ down_frame).as_quat(), 1)
    mount = ET.SubElement(flange, "body", name="cable_mount", pos=tcp.get("pos"), quat=_values(quat))
    rope = ET.parse(ROOT / "assets/rope.xml").getroot()
    links, length = settings["links"], settings["length"]
    # MuJoCo divides the mass over all vertices and omits pinned vertices from dynamic bodies.
    rope_mass = settings["mass"] * scales.mass * (links + 1) / (links + 1 - pinned_count)
    rope.attrib.update(count=f"{links + 1} 1 1", spacing=f"{length / links} 1 1",
                       pos=f"{length / 2} 0 0", radius=str(settings["radius"]), mass=str(rope_mass))
    rope.find("elasticity").attrib.update(young=str(settings["young"] * scales.bend),
                                         shear=str(settings["shear"] * scales.twist),
                                         damping=str(settings["damping"] * scales.damping))
    rope.find("pin").set("id", pin_ids)
    mount.append(rope)
    equality = ET.SubElement(root, "equality")
    for joint, value in zip(JOINTS[active_joints:], settings["home"][active_joints:]):
        ET.SubElement(equality, "joint", joint1=joint, polycoef=f"{value} 0 0 0 0",
                      solref="0.004 1", solimp="0.999 0.9999 0.001")
    xml = ET.tostring(root, encoding="unicode")
    tip_mass = settings.get("tip_mass", 0)
    if tip_mass:
        spec = mj.MjSpec.from_string(xml)
        spec.body(f"rope_{links}").mass += tip_mass
        return spec.compile()
    return mj.MjModel.from_xml_string(xml)


class RopeEnv:
    def __init__(self, scales=RopeScales(), visual=False, *, settings_overrides=None, active_joints=None,
                 obstacles=()):
        self.settings = config("env") | (settings_overrides or {})
        if active_joints is None:
            active_joints = config("train").get("active_joints", 5)
        self.scales = scales
        self.obstacles = tuple(obstacles)
        self.space = ActionSpace(active_joints)
        self.model = build_model(self.settings, scales, visual, active_joints, self.obstacles)
        self.data = mj.MjData(self.model)
        self.robot = RobotController(self.model, self.settings["home"], active_joints)
        self.dt = self.settings["dt"]
        self.period = self.settings["control_dt"]
        self.substeps = round(self.period / self.dt)
        if not math.isclose(self.substeps * self.dt, self.period):
            raise ValueError("control period must be an integer multiple of the physics step")
        self.flex_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, "rope")
        start = self.model.flex_vertadr[self.flex_id]
        self.rope_vertnum = self.model.flex_vertnum[self.flex_id]
        self.rope_vertices = slice(start, start + self.rope_vertnum)
        self.tip_vertex = self.rope_vertices.stop - 1
        pinned_count = len(str(self.settings.get("pin", "0 1")).split())
        self.pinned_count = pinned_count
        self.body_ids = self.model.flex_vertbodyid[start + pinned_count:self.rope_vertices.stop].copy()
        self.tcp_id = self.model.site("tcp").id
        self.ground_id = self.model.geom("ground").id
        self.wall_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "wall")
        seg_len = self.settings["length"] / self.settings["links"]
        self._drag_k = (0.5 * float(self.settings.get("air_density", 1.225))
                        * float(self.settings.get("aero_cd", 0.0))
                        * (2.0 * self.settings["radius"]) * seg_len)
        self.data.qpos[self.robot.qpos] = self.robot.home
        self.robot.command(self.data, self.robot.home[:active_joints])
        mj.mj_forward(self.model, self.data)
        settle_seconds = self.settings["settle_seconds"]
        settle_limit = self.settings.get("settle_limit", settle_seconds)
        mj.mj_step(self.model, self.data, nstep=round(settle_seconds / self.dt))
        while (self.data.time < settle_limit - self.dt / 2 and not self._abnormal()
               and np.max(np.abs(self.data.qvel)) > self.settings["settled_speed"]):
            interval = min(0.5, settle_limit - self.data.time)
            mj.mj_step(self.model, self.data, nstep=round(interval / self.dt))
        if self._abnormal() or np.max(np.abs(self.data.qvel)) > self.settings["settled_speed"]:
            raise RuntimeError(f"initial state failed to settle, max speed {np.max(np.abs(self.data.qvel)):.5g}")
        self.settled_time = float(self.data.time)
        self.settled_speed = float(np.max(np.abs(self.data.qvel)))
        self.data.time = 0
        self.state_type = mj.mjtState.mjSTATE_INTEGRATION
        self.initial_state = np.empty(mj.mj_stateSize(self.model, self.state_type))
        mj.mj_getState(self.model, self.data, self.initial_state, self.state_type)
        self.reset()

    def _abnormal(self):
        return self.data.warning.number[BAD_WARNINGS].any()

    def reset(self, goal=None):
        mj.mj_resetData(self.model, self.data)
        mj.mj_setState(self.model, self.data, self.initial_state, self.state_type)
        if goal is not None:
            self.data.mocap_pos[0] = goal
        mj.mj_forward(self.model, self.data)
        return self.get_observation()

    def get_observation(self):
        return {"tip": self.data.flexvert_xpos[self.tip_vertex].copy(),
                "rope": self.data.flexvert_xpos[self.rope_vertices].copy(),
                "tcp": self.data.site_xpos[self.tcp_id].copy(),
                "joints": self.data.qpos[self.robot.qpos].copy()}

    def _rope_contacts(self):
        """Ground, scene/arm/wall, and self contacts, in rollout output order."""
        first, second = (self.data.contact.flex == self.flex_id).T
        mixed = first ^ second
        ground = (self.data.contact.geom == self.ground_id).any(axis=1)
        wall = (self.data.contact.geom == self.wall_id).any(axis=1) if self.wall_id >= 0 else False
        return np.array([(mixed & ground).any(),
                         (mixed & ~ground).any() or bool((wall & ~mixed).any()),
                         (first & second).any()])

    def _apply_cross_flow_drag(self):
        if self._drag_k <= 0:
            return
        mj.mj_kinematics(self.model, self.data)
        mj.mj_flex(self.model, self.data)
        verts = self.data.flexvert_xpos[self.rope_vertices]
        start = self.pinned_count
        # Use centered tangent for interior vertices and backward tangent for the tip.
        tang = np.empty((len(self.body_ids), 3))
        if start < len(verts) - 1:
            tang[:-1] = verts[start + 1:] - verts[start - 1:-2]
        tang[-1] = verts[-1] - verts[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        vel = self.data.cvel[self.body_ids, 3:]
        v_perp = vel - (vel * tang).sum(axis=1, keepdims=True) * tang
        self.data.xfrc_applied[self.body_ids, :3] = -self._drag_k * np.linalg.norm(v_perp, axis=1, keepdims=True) * v_perp

    def execute(self, action, on_frame=None, *, record_full=True, record_tcp=False, record_pose=False,
                record_collision=True, record_rope=False, collision_substeps=False):
        result = {"action": np.asarray(action), "valid": False,
                  "physical_params": asdict(self.scales), "collision": [False, False, False],
                  "tracking_error": None}
        try:
            spline = self.space.plan(action)
        except ValueError as error:
            return dict(result, reason=str(error), executed=False)
        duration = float(spline.x[-1])
        count = math.ceil((duration + self.settings["tail_seconds"]) / self.period)
        times = np.arange(count + 1) * self.period
        commands = spline(np.minimum(times, duration))
        tip = np.empty((count + 1, 3))
        joints = np.empty((count + 1, 6))
        if record_full or record_rope:
            rope = np.empty((count + 1, self.rope_vertnum, 3))
        if record_full or record_tcp or record_pose:
            tcp = np.empty((count + 1, 3))
        if record_pose:
            orientation = np.empty((count + 1, 6))

        def record(tick):
            tip[tick] = self.data.flexvert_xpos[self.tip_vertex]
            joints[tick] = self.data.qpos[self.robot.qpos]
            if record_full or record_rope:
                rope[tick] = self.data.flexvert_xpos[self.rope_vertices]
            if record_full or record_tcp or record_pose:
                tcp[tick] = self.data.site_xpos[self.tcp_id]
            if record_pose:
                orientation[tick] = self.data.site_xmat[self.tcp_id].reshape(3, 3)[:, :2].ravel()

        record(0)
        if on_frame is not None:
            on_frame(self.data, 0)
        collision = np.zeros(3, dtype=bool)
        if record_collision and collision_substeps and self.data.ncon:
            collision |= self._rope_contacts()
        for tick, desired in enumerate(commands[1:], start=1):
            self.robot.command(self.data, desired)
            if record_collision and collision_substeps:
                for _ in range(self.substeps):
                    if self._drag_k > 0:
                        self._apply_cross_flow_drag()
                    mj.mj_step(self.model, self.data)
                    if self.data.ncon:
                        collision |= self._rope_contacts()
            else:
                if self._drag_k > 0:
                    self._apply_cross_flow_drag()
                mj.mj_step(self.model, self.data, nstep=self.substeps)
            if self._abnormal() or not np.isfinite(self.data.qpos).all():
                return dict(result, reason="MuJoCo numerical warning", executed=True)
            if record_collision and not collision_substeps and self.data.ncon:
                collision |= self._rope_contacts()
            # mj_step integrates qpos after computing these Cartesian positions.
            mj.mj_kinematics(self.model, self.data)
            mj.mj_flex(self.model, self.data)
            record(tick)
            if on_frame is not None:
                on_frame(self.data, tick)
        result.update(valid=True, executed=True, duration=duration, times=times,
                      tip_trajectory=tip, tip64=resample(times, tip),
                      joint_trajectory=joints, command_trajectory=commands, collision=collision,
                      tracking_error=float(np.max(np.abs(joints[:, :self.space.active_joints] - commands))))
        if record_full or record_rope:
            result["rope_trajectory"] = rope
        if record_full or record_tcp or record_pose:
            result["tcp_trajectory"] = tcp
        if record_pose:
            result["tcp_orientation_trajectory"] = orientation
        return result
