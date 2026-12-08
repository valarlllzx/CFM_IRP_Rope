"""Shared MuJoCo flex construction and measurements for the robot and rope bench."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from envs.config import ROOT


BAD_WARNINGS = np.array([int(warning) for warning in (
    mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL,
    mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADCTRL,
    mj.mjtWarning.mjWARN_CONTACTFULL, mj.mjtWarning.mjWARN_CNSTRFULL)])

def add_rope_chain(root, mount, settings, *, pinned):
    """Give the flex contact mesh an inextensible articulated centerline."""
    world = root.find("worldbody")
    mount_name = mount.get("name")
    links = settings["links"]
    length = settings["length"] / links
    radius = settings["radius"]
    total_mass = settings["mass"]
    fixed_links = max(pinned - 1, 0)
    mass = total_mass / (links - fixed_links)
    # Use the rod bending rigidity to set the small-angle rotational spring.
    bend = settings["young"] * np.pi * radius**4 / (4 * length)
    damping = settings["bend_damping"]
    attachment_damping = settings["rope_attachment_damping"]
    bodies = [mount_name]
    vertices = ["0 0 0"]
    parent = mount
    for link in range(links):
        free_root = link == 0 and not pinned
        name = f"rope_{link + 1}"
        body = ET.SubElement(world if free_root else parent, "body", name=name,
                             pos=mount.get("pos") if free_root else (f"{length} 0 0" if link else "0 0 0"))
        if free_root:
            ET.SubElement(body, "freejoint", name="rope_release")
            bodies[0] = name
        elif link >= fixed_links:
            # Model the extra rotational loss at the constrained end of the braid.
            local_loss = attachment_damping if pinned and link == fixed_links else 0
            ET.SubElement(body, "joint", name=f"rope_bend_{link}", type="ball", damping=str(damping + local_loss),
                          range="0 0", limited="false",
                          stiffness=str(bend), armature=str(settings.get("bend_armature", 1e-5)),
                          frictionloss=str(settings.get("bend_friction", 2e-6)))
        if link >= fixed_links:
            tip_mass = settings.get("tip_mass", 0) if link == links - 1 else 0
            link_mass = mass + tip_mass
            center = (mass / 2 + tip_mass) * length / link_mass
            polar = 0.5 * link_mass * radius**2
            transverse = mass * (3 * radius**2 + length**2) / 12
            transverse += mass * (length / 2 - center)**2 + tip_mass * (length - center)**2
            ET.SubElement(body, "inertial", pos=f"{center} 0 0", mass=str(link_mass),
                          diaginertia=f"{polar} {transverse} {transverse}")
            bodies.append(name)
            vertices.append(f"{length} 0 0")
        else:
            bodies.append(mount_name)
            vertices.append(f"{(link + 1) * length} 0 0")
        parent = body
    deformable = ET.SubElement(root, "deformable")
    flex = ET.parse(ROOT / "assets/rope.xml").getroot()
    flex.attrib.update(radius=str(radius), body=" ".join(bodies), vertex=" ".join(vertices),
                       element=" ".join(f"{i} {i + 1}" for i in range(links)))
    flex.find("contact").set("solref", f'{settings["rope_contact_time"]} 1')
    deformable.append(flex)


def drag_coefficient(settings):
    segment_length = settings["length"] / settings["links"]
    return (0.5 * float(settings.get("air_density", 1.225)) * float(settings.get("aero_cd", 0))
            * (2.0 * settings["radius"]) * segment_length)


def apply_cross_flow_drag(model, data, verts, body_ids, coefficient):
    tangent = np.diff(verts, axis=0)[-len(body_ids):]
    positions = data.xipos[body_ids]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    # Shift cvel from the root subtree COM to each moving segment's COM.
    spatial = data.cvel[body_ids]
    root_com = data.subtree_com[model.body_rootid[body_ids]]
    velocity = spatial[:, 3:] + np.cross(spatial[:, :3], positions - root_com)
    cross_flow = velocity - np.sum(velocity * tangent, axis=1, keepdims=True) * tangent
    data.xfrc_applied[body_ids, :3] = -coefficient * np.linalg.norm(cross_flow, axis=1, keepdims=True) * cross_flow
