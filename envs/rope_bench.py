"""A rope-only MuJoCo bench with a fixed clamp or a driven linear stage."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from envs.config import ROOT
from envs.flex_rope import BAD_WARNINGS, add_rope_chain, apply_cross_flow_drag, drag_coefficient


TRIAL_SECONDS = {
    "static_sag": 8.0,
    "free_drop": 1.2,
    "recoil": 1.8,
    "axial_compression": 1.1,
    "free_oscillation": 8.0,
    "ground_stack": 2.4,
    "cylinder_wrap": 5.0,
    "fast_reciprocation": 2.2,
}
RECOIL_START = 0.34
RECOIL_DURATION = 0.12
RECOIL_TRAVEL = 0.12
AXIAL_TRAVEL = 0.055
AXIAL_DURATION = 0.10


def stage_target(trial, time):
    if trial in {"recoil", "axial_compression"}:
        travel, duration = ((RECOIL_TRAVEL, RECOIL_DURATION) if trial == "recoil"
                            else (AXIAL_TRAVEL, AXIAL_DURATION))
        phase = np.clip((time - RECOIL_START) / duration, 0, 1)
        return travel * phase**3 * (10 - 15 * phase + 6 * phase**2)
    phase = np.clip((time - 0.30) / 1.30, 0, 1)
    return 0.15 * np.sin(np.pi * phase)**2 * np.sin(2 * np.pi * 2.25 * 1.30 * phase)


class RopeBench:
    def __init__(self, settings, trial):
        self.settings = settings
        self.trial = trial
        self.driven = trial in {"recoil", "axial_compression", "fast_reciprocation"}
        self.dt = settings["dt"]
        self.period = settings["control_dt"]
        self.stride = round(self.period / self.dt)
        free = trial in {"free_drop", "ground_stack"}
        vertical = self.driven or trial == "free_oscillation"
        scene = ET.parse(ROOT / "assets/scene.xml").getroot()
        scene.set("model", f"rope bench - {trial}")
        scene.find("option").attrib.update(timestep=str(self.dt), gravity=f'0 0 -{settings["gravity"]}')
        world = scene.find("worldbody")
        world.remove(world.find("body[@name='goal_marker']"))
        height = 1.65 if vertical or trial == "static_sag" else 1.12
        mount = ET.SubElement(world, "body", name="clamp", pos=f"0 0 {height}", gravcomp="1")
        if vertical:
            mount.set("xyaxes", "0 0 -1 0 1 0")
        if self.driven:
            axis = "1 0 0" if trial == "axial_compression" else "0 0 1"
            ET.SubElement(mount, "joint", name="stage", type="slide", axis=axis)
            ET.SubElement(mount, "inertial", pos="0 0 0", mass="0.20", diaginertia="0.002 0.002 0.002")
            actuators = ET.SubElement(scene, "actuator")
            ET.SubElement(actuators, "position", name="stage", joint="stage", kp="8000", kv="35")
        if trial == "cylinder_wrap":
            ET.SubElement(world, "geom", name="cylinder", type="cylinder",
                          fromto="0.32 -0.35 0.80 0.32 0.35 0.80", size="0.12",
                          rgba="0.36 0.51 0.61 1", friction="0.45 0.005 0.0001")
        pinned = 0 if free else len(settings["pin"].split())
        add_rope_chain(scene, mount, settings, pinned=pinned)
        self.model = mj.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.flex_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_FLEX, "rope")
        self.clamp_id = self.model.body("clamp").id
        self.body_ids = self.model.flex_vertbodyid[max(1, pinned):].copy()
        self.floor_id = self.model.geom("ground").id
        self.cylinder_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM, "cylinder")
        self.drag = drag_coefficient(settings)

    def place_initial_shape(self):
        """Give release tests a known centerline with exact segment rest lengths."""
        links = self.settings["links"]
        if self.trial == "free_drop":
            angle = np.linspace(-1.48, 1.48, links)
            direction = np.column_stack([np.cos(angle), np.zeros(links), np.sin(angle)])
        elif self.trial in {"free_oscillation", "axial_compression"}:
            if self.trial == "free_oscillation":
                angle = 0.45 * np.sin(np.linspace(0.0, np.pi / 2, links))
            else:
                # Break exact symmetry with a small lateral imperfection.
                pinned_edges = len(self.settings["pin"].split()) - 1
                angle = np.r_[np.zeros(pinned_edges), 0.006 * np.sin(np.linspace(0, np.pi, links - pinned_edges))]
            direction = np.column_stack([np.sin(angle), np.zeros(links), -np.cos(angle)])
        elif self.trial == "ground_stack":
            angle = 2 * np.pi * 2.5 * np.arange(links + 1) / links
            helix = np.column_stack([np.cos(angle), np.sin(angle), 0.22 * angle])
            direction = np.diff(helix, axis=0)
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        else:
            return
        tangent_x = np.array([1.0, 0, 0])
        cross = np.cross(tangent_x, direction)
        sine = np.linalg.norm(cross, axis=1)
        theta = np.arctan2(sine, direction[:, 0])
        frames = Rotation.from_rotvec(cross * (theta / np.maximum(sine, 1e-12))[:, None])
        parent = Rotation.from_matrix(self.data.xmat[self.clamp_id].reshape(3, 3))
        for index, frame in enumerate(frames, start=1):
            body = self.model.body(f"rope_{index}").id
            if self.model.body_jntnum[body]:
                joint = self.model.body_jntadr[body]
                address = self.model.jnt_qposadr[joint]
                free = self.model.jnt_type[joint] == mj.mjtJoint.mjJNT_FREE
                q = frame if free else parent.inv() * frame
                start = address + 3 if free else address
                self.data.qpos[start:start + 4] = np.roll(q.as_quat(), 1)
            parent = frame

    def run(self):
        mj.mj_resetData(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        self.place_initial_shape()
        times, rope, axial, stage, stage_displacement, stage_command, speeds = [], [], [], [], [], [], []
        first_contacts = dict(ground=None, self=None, cylinder=None)
        min_contact_distance = dict(ground=None, self=None, cylinder=None)
        count = round(TRIAL_SECONDS[self.trial] / self.dt)
        for step in range(count + 1):
            time = step * self.dt
            if self.driven:
                self.data.ctrl[0] = stage_target(self.trial, time)
            if self.trial in {"static_sag", "cylinder_wrap"}:
                # Relax to the static equilibrium. The dynamic trials use only
                # the shared material damping, contact, and aerodynamic drag.
                self.data.qvel[:] *= np.exp(-3.0 * self.dt)
            mj.mj_step1(self.model, self.data)
            verts = self.data.flexvert_xpos
            apply_cross_flow_drag(self.model, self.data, verts, self.body_ids, self.drag)
            sample = step % self.stride == 0
            velocity = self.data.qvel.copy() if sample else None
            mj.mj_step2(self.model, self.data)
            if self.data.warning.number[BAD_WARNINGS].any() or not np.isfinite(self.data.qpos).all():
                break
            contacts = self.data.contact
            rope_count = np.sum(contacts.flex == self.flex_id, axis=1)
            masks = {
                "ground": (rope_count == 1) & np.any(contacts.geom == self.floor_id, axis=1),
                "self": rope_count == 2,
                "cylinder": (rope_count == 1) & np.any(contacts.geom == self.cylinder_id, axis=1)
                if self.cylinder_id >= 0 else np.zeros(self.data.ncon, dtype=bool),
            }
            for name, mask in masks.items():
                if mask.any():
                    distance = float(contacts.dist[mask].min())
                    if first_contacts[name] is None:
                        first_contacts[name] = time
                        min_contact_distance[name] = distance
                    else:
                        min_contact_distance[name] = min(min_contact_distance[name], distance)
            if sample:
                times.append(time)
                rope.append(verts.copy())
                # Project the parent-side joint reaction onto each link in
                # the same pre-integration state as the sampled geometry.
                integrated = self.data.qvel.copy()
                self.data.qvel[:] = velocity
                mj.mj_rnePostConstraint(self.model, self.data)
                self.data.qvel[:] = integrated
                tangents = np.diff(verts, axis=0)[-len(self.body_ids):]
                tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
                load = np.full(len(verts) - 1, np.nan)
                load[-len(self.body_ids):] = -np.sum(self.data.cfrc_int[self.body_ids, 3:] * tangents, axis=1)
                axial.append(load)
                stage.append(self.data.xpos[self.clamp_id, 0])
                # The clamp displacement from kinematics corresponds to the same
                # pre-integration state as the stored vertices and solved loads.
                z = self.data.xpos[self.clamp_id, 2]
                stage_displacement.append(1.65 - z if self.trial == "axial_compression" else stage[-1])
                stage_command.append(self.data.ctrl[0] if self.driven else 0.0)
                speeds.append(float(np.max(np.abs(self.data.qvel))))
        return dict(
            completed=step == count and not bool(self.data.warning.number[BAD_WARNINGS].any()),
            times=np.asarray(times), rope_m=np.asarray(rope), signed_edge_load_n=np.asarray(axial),
            stage_x_m=np.asarray(stage), stage_target_m=np.asarray(stage_command),
            stage_displacement_m=np.asarray(stage_displacement),
            max_qvel=np.asarray(speeds), first_contact_s=first_contacts,
            min_contact_distance_m=min_contact_distance, warnings=self.data.warning.number.tolist(),
            moving_mass_kg=float(self.model.body_mass[self.body_ids].sum()),
        )
