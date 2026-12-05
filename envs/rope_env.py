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
    mass: float = 1
    bend: float = 1
    twist: float = 1
    damping: float = 1


def _values(values):
    return " ".join(str(value) for value in values)


def build_model(settings, scales, visual=False, active_joints=3, obstacles=()):
    root = ET.parse(ROOT / "assets/scene.xml").getroot()
    arm = ET.parse(ROOT / "assets/ur5e/ur5e.xml").getroot()
    arm.find("compiler").set("meshdir", (ROOT / "assets/ur5e/assets").as_posix())
    for tag in ("compiler", "default", "asset", "actuator"):
        root.append(arm.find(tag))
    base = arm.find("worldbody/body")
    base.set("pos", f'0 0 {settings["base_height"]}')
    root.find("worldbody").append(base)
    if visual and settings["base_height"] > 0:
        height = settings["base_height"] / 2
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
    tcp.attrib.update(pos="0 0.115 0", name="tcp")
    plain = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(plain)
    data.qpos[:6] = settings["home"]
    mj.mj_kinematics(plain, data)
    local = data.body("wrist_3_link").xmat.reshape(3, 3)
    down_frame = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    quat = np.roll(Rotation.from_matrix(local.T @ down_frame).as_quat(), 1)
    mount = ET.SubElement(flange, "body", name="cable_mount", pos=tcp.get("pos"), quat=_values(quat))
    cable = ET.parse(ROOT / "assets/rope.xml").getroot()
    cable.attrib.update(count=f'{settings["links"] + 1} 1 1', size=str(settings["length"]))
    for field in cable.find("plugin"):
        key = field.get("key")
        field.set("value", str(settings[key] * getattr(scales, key)))
    cable.find("joint").set("damping", str(settings["damping"] * scales.damping))
    cable.find("geom").attrib.update(size=str(settings["radius"]),
                                    mass=str(settings["mass"] * scales.mass / settings["links"]))
    mount.append(cable)
    equality = ET.SubElement(root, "equality")
    for joint, value in zip(JOINTS[active_joints:], settings["home"][active_joints:]):
        ET.SubElement(equality, "joint", joint1=joint, polycoef=f"{value} 0 0 0 0",
                      solref="0.004 1", solimp="0.999 0.9999 0.001")
    xml = ET.tostring(root, encoding="unicode")
    tip_mass = settings.get("tip_mass", 0)
    if tip_mass:
        spec = mj.MjSpec.from_string(xml)
        last_body = spec.body("rope_B_last")
        last_body.add_geom(name="diagnostic_tip_load", type=mj.mjtGeom.mjGEOM_SPHERE,
                           pos=spec.site("rope_S_last").pos, size=[0.003, 0, 0],
                           mass=tip_mass, contype=0, conaffinity=0)
        return spec.compile()
    return mj.MjModel.from_xml_string(xml)


class RopeEnv:
    def __init__(self, scales=RopeScales(), visual=False, *, settings_overrides=None, active_joints=3,
                 obstacles=()):
        self.settings = config("env") | (settings_overrides or {})
        self.scales = scales
        self.obstacles = tuple(obstacles)
        self.space = ActionSpace(active_joints)
        self.model = build_model(self.settings, scales, visual, active_joints, obstacles)
        self.data = mj.MjData(self.model)
        self.robot = RobotController(self.model, self.settings["home"], active_joints)
        self.dt = self.settings["dt"]
        self.period = self.settings["control_dt"]
        self.substeps = round(self.period / self.dt)
        if not math.isclose(self.substeps * self.dt, self.period):
            raise ValueError("control period must be an integer multiple of the physics step")
        self.body_ids = np.array([i for i in range(self.model.nbody)
                                  if self.model.body(i).name.startswith("rope_B")])
        if len(self.body_ids) != self.settings["links"]:
            raise ValueError("unexpected cable body names or segment count")
        self.tip_id = self.model.site("rope_S_last").id
        self.tcp_id = self.model.site("tcp").id
        self.ground_id = self.model.geom("ground").id
        self.cable_geom = np.isin(self.model.geom_bodyid, self.body_ids)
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
        tip = self.data.site_xpos[self.tip_id].copy()
        return {"tip": tip, "rope": np.vstack((self.data.xpos[self.body_ids], tip)),
                "tcp": self.data.site_xpos[self.tcp_id].copy(),
                "joints": self.data.qpos[self.robot.qpos].copy()}

    def execute(self, action, on_frame=None, *, record_full=True, record_tcp=False, record_pose=False,
                record_collision=True, record_rope=False, collision_substeps=False):
        result = {"action": np.asarray(action), "valid": False,
                  "physical_params": asdict(self.scales), "collision": [False, False, False],
                  "tracking_error": None}
        try:
            spline = self.space.plan(action)
        except ValueError as error:
            return dict(result, reason=str(error), executed=False)
        duration = spline.x[-1]
        count = math.ceil((duration + self.settings["tail_seconds"]) / self.period)
        times = np.arange(count + 1) * self.period
        commands = spline(np.minimum(times, duration))
        tip = np.empty((count + 1, 3))
        joints = np.empty((count + 1, 6))
        if record_full or record_rope:
            rope = np.empty((count + 1, len(self.body_ids) + 1, 3))
        if record_full or record_tcp or record_pose:
            tcp = np.empty((count + 1, 3))
        if record_pose:
            orientation = np.empty((count + 1, 6))

        def record(tick):
            tip[tick] = self.data.site_xpos[self.tip_id]
            joints[tick] = self.data.qpos[self.robot.qpos]
            if record_full or record_rope:
                rope[tick, :-1] = self.data.xpos[self.body_ids]
                rope[tick, -1] = tip[tick]
            if record_full or record_tcp or record_pose:
                tcp[tick] = self.data.site_xpos[self.tcp_id]
            if record_pose:
                orientation[tick] = self.data.site_xmat[self.tcp_id].reshape(3, 3)[:, :2].ravel()

        record(0)
        if on_frame is not None:
            on_frame(self.data, 0)
        collision = np.zeros(3, dtype=bool)
        def contacts():
            if self.data.ncon:
                pairs = self.data.contact.geom
                first, second = self.cable_geom[pairs].T
                mixed = first ^ second
                ground = np.any(pairs == self.ground_id, axis=1)
                collision[:] |= [np.any(mixed & ground), np.any(mixed & ~ground), np.any(first & second)]

        if record_collision and collision_substeps:
            contacts()
        for tick, desired in enumerate(commands[1:], start=1):
            self.robot.command(self.data, desired)
            if record_collision and collision_substeps:
                for _ in range(self.substeps):
                    mj.mj_step(self.model, self.data)
                    contacts()
            else:
                mj.mj_step(self.model, self.data, nstep=self.substeps)
            if self._abnormal() or not np.isfinite(self.data.qpos).all():
                return dict(result, reason="MuJoCo numerical warning", executed=True)
            if record_collision and not collision_substeps:
                contacts()
            mj.mj_kinematics(self.model, self.data)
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
