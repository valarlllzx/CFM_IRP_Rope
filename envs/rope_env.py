"""Headless MuJoCo rollout and whole-integrator reset."""

from dataclasses import asdict, dataclass
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from envs.config import ROOT, config
from envs.flex_rope import BAD_WARNINGS, add_rope_chain, apply_cross_flow_drag, drag_coefficient
from envs.obstacles import ObstacleSpec
from envs.robot_controller import JOINTS, RobotController
from envs.trajectory import ActionSpace, resample


@dataclass(frozen=True)
class RopeScales:
    """Scale rope mass, bending stiffness, and hinge damping."""

    mass: float = 1
    bend: float = 1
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
    # Part 1 / obstacle scenes: support legacy (radius, pos) tuples and ObstacleSpec/dict entries.
    for index, obstacle in enumerate(obstacles):
        spec = ObstacleSpec.from_entry(obstacle)
        ET.SubElement(root.find("worldbody"), "geom", **spec.to_mj_attrib(index))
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
    equality = ET.SubElement(root, "equality")
    for joint, value in zip(JOINTS[active_joints:], settings["home"][active_joints:]):
        ET.SubElement(equality, "joint", joint1=joint, polycoef=f"{value} 0 0 0 0",
                      solref="0.004 1", solimp="0.999 0.9999 0.001")
    rope_settings = settings | {
        "mass": settings["mass"] * scales.mass,
        "young": settings["young"] * scales.bend,
        "bend_damping": settings["bend_damping"] * scales.damping,
        "rope_attachment_damping": settings["rope_attachment_damping"] * scales.damping,
    }
    add_rope_chain(root, mount, rope_settings, pinned=pinned_count)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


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
        self.obstacle_ids = np.array(
            [mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, f"obstacle_{i}")
             for i in range(len(self.obstacles))],
            dtype=int,
        )
        self.robot_geom_ids = self._find_robot_geom_ids()
        self._obs_geom_mask = np.zeros(self.model.ngeom + 1, dtype=bool)
        if len(self.obstacle_ids):
            self._obs_geom_mask[self.obstacle_ids] = True
        self._robot_geom_mask = np.zeros(self.model.ngeom + 1, dtype=bool)
        if len(self.robot_geom_ids):
            self._robot_geom_mask[self.robot_geom_ids] = True
        self._drag_k = drag_coefficient(self.settings)
        self.data.qpos[self.robot.qpos] = self.robot.home
        self.robot.command(self.data, self.robot.home[:active_joints])
        mj.mj_forward(self.model, self.data)
        settle_seconds = self.settings["settle_seconds"]
        settle_limit = self.settings.get("settle_limit", settle_seconds)
        # Relax only the starting state. Rollouts use the hinge losses and drag.
        relaxation = math.exp(-3 * self.dt)
        for _ in range(round(settle_seconds / self.dt)):
            self.data.qvel[:] *= relaxation
            mj.mj_step(self.model, self.data)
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

    def _find_robot_geom_ids(self):
        """Return collision geom IDs for the UR5e arm plus full rigid stick."""
        base_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "base")
        mount_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "cable_mount")
        stick_vis = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "stick_visual")
        arm_bodies = set()
        for b in range(1, self.model.nbody):
            cur = b
            is_mount = False
            while cur > 0:
                if cur == mount_id:
                    is_mount = True
                    break
                if cur == base_id:
                    arm_bodies.add(b)
                    break
                cur = int(self.model.body_parentid[cur])
            if is_mount:
                continue
        ids = [
            g for g in range(self.model.ngeom)
            if int(self.model.geom_bodyid[g]) in arm_bodies
            and (int(self.model.geom_contype[g]) > 0 or g == stick_vis)
        ]
        return np.array(ids, dtype=int)

    def _rope_contacts(self):
        """Ground, scene/arm/wall, and self contacts, in rollout output order."""
        first, second = (self.data.contact.flex == self.flex_id).T
        mixed = first ^ second
        ground = (self.data.contact.geom == self.ground_id).any(axis=1)
        wall = (self.data.contact.geom == self.wall_id).any(axis=1) if self.wall_id >= 0 else False
        return np.array([(mixed & ground).any(),
                         (mixed & ~ground).any() or bool((wall & ~mixed).any()),
                         (first & second).any()])

    def _obstacle_contacts(self):
        """Return (rope_hit_obstacle, arm_hit_obstacle) booleans for active contacts."""
        if not len(self.obstacle_ids) or not self.data.ncon:
            return False, False
        geoms = self.data.contact.geom
        has_obs = self._obs_geom_mask[geoms].any(axis=1)
        if not has_obs.any():
            return False, False
        first, second = (self.data.contact.flex == self.flex_id).T
        rope_mixed = first ^ second
        rope_hit = bool((has_obs & rope_mixed).any())
        arm_hit = bool((has_obs & self._robot_geom_mask[geoms].any(axis=1)).any())
        return rope_hit, arm_hit

    def _apply_cross_flow_drag(self):
        apply_cross_flow_drag(self.model, self.data, self.data.flexvert_xpos[self.rope_vertices],
                              self.body_ids, self._drag_k)

    def execute(self, action, on_frame=None, *, record_full=True, record_tcp=False, record_pose=False,
                record_collision=True, record_rope=False, collision_substeps=False):
        result = {"action": np.asarray(action), "valid": False,
                  "physical_params": asdict(self.scales), "collision": [False, False, False],
                  "obstacle_collision": False, "arm_obstacle_collision": False,
                  "first_obstacle_contact_s": None, "tracking_error": None}
        try:
            spline = self.space.plan(action)
        except ValueError as error:
            return dict(result, reason=str(error), executed=False)
        duration = float(spline.x[-1])
        count = math.ceil((duration + self.settings["tail_seconds"]) / self.period)
        times = np.arange(count + 1) * self.period
        command_times = np.minimum(times, duration)
        commands = spline(command_times)
        velocities = spline(command_times, 1)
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
        obs_hit = False
        arm_obs_hit = False
        first_obs_time = None

        def check_contacts():
            nonlocal obs_hit, arm_obs_hit, first_obs_time
            if not self.data.ncon:
                return
            if record_collision:
                collision[:] |= self._rope_contacts()
            if len(self.obstacle_ids):
                r_obs, a_obs = self._obstacle_contacts()
                if r_obs:
                    obs_hit = True
                    if first_obs_time is None:
                        first_obs_time = float(self.data.time)
                if a_obs:
                    arm_obs_hit = True

        if collision_substeps:
            check_contacts()
        check_substeps = collision_substeps and (record_collision or len(self.obstacle_ids))
        for tick, (desired, velocity) in enumerate(zip(commands[1:], velocities[1:]), start=1):
            self.robot.command(self.data, desired, velocity)
            if self._drag_k > 0 or check_substeps:
                for _ in range(self.substeps):
                    if self._drag_k > 0:
                        mj.mj_step1(self.model, self.data)
                        self._apply_cross_flow_drag()
                        mj.mj_step2(self.model, self.data)
                    else:
                        mj.mj_step(self.model, self.data)
                    if check_substeps:
                        check_contacts()
            else:
                mj.mj_step(self.model, self.data, nstep=self.substeps)
            if self._abnormal() or not np.isfinite(self.data.qpos).all():
                return dict(result, reason="MuJoCo numerical warning", executed=True)
            if not collision_substeps:
                check_contacts()
            # mj_step integrates qpos after computing these Cartesian positions.
            mj.mj_kinematics(self.model, self.data)
            mj.mj_flex(self.model, self.data)
            record(tick)
            if on_frame is not None:
                on_frame(self.data, tick)
        result.update(valid=True, executed=True, duration=duration, times=times,
                      tip_trajectory=tip, tip64=resample(times, tip),
                      joint_trajectory=joints, command_trajectory=commands, collision=collision,
                      obstacle_collision=obs_hit, arm_obstacle_collision=arm_obs_hit,
                      first_obstacle_contact_s=first_obs_time,
                      tracking_error=float(np.max(np.abs(joints[:, :self.space.active_joints] - commands))))
        if record_full or record_rope:
            result["rope_trajectory"] = rope
        if record_full or record_tcp or record_pose:
            result["tcp_trajectory"] = tcp
        if record_pose:
            result["tcp_orientation_trajectory"] = orientation
        return result
