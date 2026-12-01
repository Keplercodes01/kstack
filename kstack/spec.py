"""The body spec: everything the agent is told about its body, as plain text.

Numbers only, read from the model. There is no forward kinematics here; the
agent works out where its arms are from these numbers and what it sees.
"""

import json

import mujoco
import numpy as np

from . import body as body_module
from .body import Body

FIXED_ROOT = "pelvis"


def _round(values, digits=4) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in values]


def _robot_joints(model: mujoco.MjModel) -> list[int]:
    """The robot's own joints: the ones with a motor. Scene objects are left out."""
    return [int(model.actuator_trnid[a, 0]) for a in range(model.nu)]


def _hand_extent(model: mujoco.MjModel, link: str) -> tuple[list[float], list[float]]:
    """Bounding box of everything attached to `link`, in that link's frame."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    link_id = model.body(link).id
    link_rotation = data.xmat[link_id].reshape(3, 3)
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != link_id or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        world = model.mesh_vert[start : start + count] @ data.geom_xmat[geom].reshape(3, 3).T
        world += data.geom_xpos[geom]
        points.append((world - data.xpos[link_id]) @ link_rotation)
    points = np.vstack(points)
    return _round(points.min(axis=0), 3), _round(points.max(axis=0), 3)


def body_spec(body: Body) -> str:
    model = body.model
    root = model.body(FIXED_ROOT)
    if body.full:
        form = [
            f"Unitree H2 Plus humanoid, whole body: two 6-joint legs, a 3-joint waist, a 2-joint neck, two 7-joint arms and two 22-joint five-finger hands, {len(body.joints)} joints.",
            "Nothing holds it up. It stands on its own feet on the floor (z = 0) and it can fall over.",
            "World frame: x forward, y left, z up, in metres. Gravity is 9.81 m/s^2 along -z.",
            f"At the start the {FIXED_ROOT} frame is at world {_round(root.pos)} with the same axes as the world. From then on it moves freely.",
        ]
    else:
        form = [
            f"Unitree H2 Plus humanoid, upper body: a 3-joint waist, a 2-joint neck, two 7-joint arms and two 22-joint five-finger hands, {len(body.joints)} joints.",
            "The pelvis is fixed in space and the legs do not move.",
            "World frame: x forward, y left, z up, in metres. Gravity is 9.81 m/s^2 along -z.",
            f"The {FIXED_ROOT} frame sits at world {_round(root.pos)} with the same axes as the world.",
        ]
    lines = [
        "BODY",
        *form,
        "",
        "LINKS",
        "One line per moving link. Each link turns about one joint, whose axis passes through",
        "the link's origin. pos and quat (w x y z) place the link's frame in its parent's frame",
        "when the joint is at 0. axis and com (centre of mass) are in the link's own frame.",
    ]
    for joint in _robot_joints(model):
        link = model.jnt_bodyid[joint]
        entry = {
            "link": model.body(link).name,
            "parent": model.body(model.body_parentid[link]).name,
            "joint": model.joint(joint).name.removesuffix("_joint"),
            "axis": _round(model.jnt_axis[joint]),
            "pos": _round(model.body_pos[link]),
            "quat": _round(model.body_quat[link]),
            "mass_kg": round(float(model.body_mass[link]), 3),
            "com": _round(model.body_ipos[link]),
        }
        lines.append(json.dumps(entry))

    lines += [
        "",
        "JOINTS",
        "Angles are in degrees. A positive angle is a right-handed rotation about the joint's axis.",
        "At the start every joint is at 0.",
    ]
    for joint in body.joints:
        entry = {
            "joint": joint.name,
            "min_deg": round(joint.lower, 1),
            "max_deg": round(joint.upper, 1),
            "max_speed_deg_per_s": round(joint.max_velocity),
            "max_torque_nm": round(joint.max_torque, 3),
            "default_stiffness_nm_per_deg": float(f"{joint.stiffness:.3g}"),
            "default_damping_nm_s_per_deg": float(f"{joint.damping:.3g}"),
        }
        lines.append(json.dumps(entry))

    lines += [
        "",
        "MOTORS",
        "Each joint has a motor. At every instant it applies, clipped to +/- max_torque:",
        "  motor torque = stiffness * (target angle - angle) - damping * angular speed + torque",
        "You command all four inputs over time in the motion file: the joint's own name sets its",
        "target angle (deg), and <joint>.stiffness (Nm/deg), <joint>.damping (Nm*s/deg) and",
        "<joint>.torque (Nm) set the rest. Stiffness and damping can go from 0 up to "
        f"{body_module.MAX_GAIN_FACTOR:g} times their defaults;",
        "torque from -max_torque to +max_torque. Until you set them, stiffness and damping are at their",
        "defaults and torque is 0. With stiffness and damping at 0, the motor applies exactly the torque you give.",
        "",
        "HANDS",
        "Each palm (hand_C_MC) is rigidly attached to its wrist_yaw link; the finger links above hang from it.",
        "Palm bounding box in the palm's own frame, metres:",
    ]
    for side in ("left", "right"):
        low, high = _hand_extent(model, f"{side}_hand_C_MC")
        lines.append(json.dumps({"link": f"{side}_hand_C_MC", "min": low, "max": high}))

    lines += [
        "",
        "TOUCH",
        "Each patch reports two forces in newtons: touch_<patch> pressing into it, shear_<patch> dragging along it.",
        "Each finger has a tip patch (its last link and pad) and a base patch (the rest of the finger).",
        "Each sole is split into heel and toe halfway along the foot; the torso into chest and back, and the",
        "pelvis into front and back, at their centre of mass. Every other patch covers all of its links.",
    ]
    for patch in body.touch_patches:
        entry = {"patch": patch.name, "links": sorted(model.body(i).name for i in patch.bodies)}
        if patch.split:
            entry["part"] = "x below split" if patch.rear else "x above split"
            entry["split_x_in_link_frame"] = round(patch.split[1], 3)
        lines.append(json.dumps(entry))

    lines += [
        "",
        "CAMERAS",
        "Two cameras. The head camera is in the face, at eye height. It looks straight along the head's forward",
        "axis (+x of the link) and turns only when the neck (head_pitch, then head_yaw) or the body turns it.",
        json.dumps(
            {
                "link": body_module.CAMERA_LINK,
                "pos": body_module.CAMERA_POS,
                "looks": "straight forward along +x of the link",
                "vertical_fov_deg": body_module.CAMERA_FOVY,
                "image_px": [body_module.CAMERA_WIDTH, body_module.CAMERA_HEIGHT],
            }
        ),
        "The outside camera is a third-person view from the front left and above, about 2.8 m away, showing your",
        "whole body and what is around it. It follows your pelvis as you move, keeping the same offset from it,",
        "but never turns or tilts: it always looks the same way in the world.",
        json.dumps(
            {
                "camera": body_module.OUTSIDE_CAMERA,
                "pos_from_pelvis_world_axes": _round(np.array(body_module.OUTSIDE_POS) - [0, 0, body_module.PELVIS_HEIGHT]),
                "looks_at_from_pelvis_world_axes": _round(
                    np.array(body_module.OUTSIDE_TARGET) - [0, 0, body_module.PELVIS_HEIGHT]
                ),
                "vertical_fov_deg": body_module.OUTSIDE_FOVY,
                "image_px": [body_module.CAMERA_WIDTH, body_module.CAMERA_HEIGHT],
            }
        ),
    ]
    return "\n".join(lines)
