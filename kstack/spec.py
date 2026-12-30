"""The body spec: everything the agent is told about its body, as plain text.

Numbers only, read from the model. There is no forward kinematics here; the
agent works out where its arms are from these numbers and what it sees.
"""

import json

import mujoco
import numpy as np

from . import body as body_module
from .body import Body, outside_view
from .robots import SIDES


def _round(values, digits=4) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in values]


def _robot_joints(body: Body) -> list[int]:
    """The robot's own joints: the ones with a motor. Whatever a scene brings is left out."""
    return [int(body.model.actuator_trnid[joint.actuator, 0]) for joint in body.joints]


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


def _sideless(link: str) -> str:
    return link.removeprefix("left_").removeprefix("right_")


def _parts(body: Body) -> str:
    """What the body is made of, with the number of joints in each part."""
    model, anatomy = body.model, body.anatomy
    moving = {model.body(model.jnt_bodyid[joint]).name for joint in _robot_joints(body)}

    def count(links) -> int:
        return sum(link in moving for link in links)

    parts = [f"two {count(anatomy.legs) // 2}-joint legs"] if body.full else []
    parts += [f"a {count(part)}-joint {name}" for name, part in (("waist", anatomy.waist), ("neck", anatomy.neck)) if count(part)]
    parts.append(f"two {count(anatomy.arm)}-joint arms")
    fingers = count(anatomy.fingers) // 2
    return ", ".join(parts) + " and two " + (f"{fingers}-joint " if fingers else "") + body.hand.words


def _finger_patches(body: Body) -> list[str]:
    if any(patch.name.endswith("_base") for patch in body.touch_patches):
        return ["Each finger has a tip patch (its last link and pad) and a base patch (the rest of the finger)."]
    return ["Each finger has one patch, its tip."] if body.hand.fingers else []


def _what_turns_the_head(body: Body) -> str:
    links = {body.model.body(body.model.jnt_bodyid[joint]).name: body.model.joint(joint).name for joint in _robot_joints(body)}
    neck = [links[link].removesuffix("_joint") for link in body.anatomy.neck if link in links]
    return f"the neck ({', then '.join(neck)}) or the body" if neck else "the waist or the body (you have no neck)"


def _facing(turn: np.ndarray) -> str:
    """How the pelvis frame stands in the world at the start, from its rotation matrix there."""
    if np.allclose(turn, np.eye(3), atol=1e-4):
        return "with the same axes as the world"
    heading = np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))
    return (
        f"turned {heading:.4g} degrees about the world's z: its x axis, your forward, points along world "
        f"{_round(turn[:, 0])}, and its y axis, your left, along world {_round(turn[:, 1])}"
    )


def body_spec(body: Body) -> str:
    model = body.model
    pelvis = body.pelvis
    root = model.body(pelvis)
    turn = np.zeros(9)
    mujoco.mju_quat2Mat(turn, root.quat)
    turn = turn.reshape(3, 3)  # from the pelvis's axes to the world's, at the start
    straight = np.allclose(turn, np.eye(3), atol=1e-4)
    axes = "x forward, y left, z up" if straight else "z up"  # turned, its x and y are not yours
    if body.full:
        form = [
            f"{body.robot.label} humanoid, whole body: {_parts(body)}, {len(body.joints)} joints.",
            "Nothing holds it up. It stands on its own feet on the floor (z = 0) and it can fall over.",
            f"World frame: {axes}, in metres. Gravity is 9.81 m/s^2 along -z.",
            f"At the start the {pelvis} frame is at world {_round(root.pos)} {_facing(turn)}. From then on it moves freely.",
        ]
    else:
        form = [
            f"{body.robot.label} humanoid, upper body: {_parts(body)}, {len(body.joints)} joints.",
            "The pelvis is fixed in space and the legs do not move.",
            f"World frame: {axes}, in metres. Gravity is 9.81 m/s^2 along -z.",
            f"The {pelvis} frame sits at world {_round(root.pos)} {_facing(turn)}.",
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
    for joint in _robot_joints(body):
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
    slides = any(joint.slides for joint in body.joints)
    if slides:
        lines.append("A joint with limits in mm slides along its axis instead of turning about it.")
    for joint in body.joints:
        entry = {
            "joint": joint.name,
            f"min_{joint.unit}": round(joint.lower, 1),
            f"max_{joint.unit}": round(joint.upper, 1),
            f"max_speed_{joint.unit}_per_s": round(joint.max_velocity),
            f"max_{'force' if joint.slides else 'torque'}_{joint.force.lower()}": round(joint.max_torque, 3),
            f"default_stiffness_{joint.force.lower()}_per_{joint.unit}": float(f"{joint.stiffness:.3g}"),
            f"default_damping_{joint.force.lower()}_s_per_{joint.unit}": float(f"{joint.damping:.3g}"),
        }
        lines.append(json.dumps(entry))

    lines += [
        "",
        "MOTORS",
        "Each joint has a motor. At every instant it applies:",
        "  motor torque = stiffness * (target angle - angle) - damping * angular speed + torque",
        "clipped to what the motor can give at its speed, like a real electric motor: max_torque at rest,",
        "falling in a straight line to none at max_speed. Torque that slows the joint down always has max_torque.",
        "You command all four inputs over time in the motion file: the joint's own name sets its",
        "target angle (deg), and <joint>.stiffness (Nm/deg), <joint>.damping (Nm*s/deg) and",
        "<joint>.torque (Nm) set the rest. Stiffness and damping can go from 0 up to "
        f"{body_module.MAX_GAIN_FACTOR:g} times their defaults.",
        "A target angle past a joint's limit is taken, and the motor aims at the limit instead. Until you set them, stiffness and damping are at their",
        "defaults and torque is 0. With stiffness and damping at 0, the motor applies exactly the torque you give.",
    ]
    if slides:
        lines.append("For a joint that slides, read mm for deg and N for Nm throughout.")
    palm = body.anatomy.parts["left_palm"]
    wrist = model.body(model.body_parentid[model.body(palm).id]).name
    lines += [
        "",
        "HANDS",
        f"Each palm ({_sideless(palm)}) is rigidly attached to its {_sideless(wrist).removesuffix('_link')} link; "
        + ("the finger links above hang from it." if body.hand.fingers else "it is the whole hand, and its fingers do not move."),
        "Palm bounding box in the palm's own frame, metres:",
    ]
    for side in SIDES:
        palm = body.anatomy.parts[f"{side}_palm"]
        low, high = _hand_extent(model, palm)
        lines.append(json.dumps({"link": palm, "min": low, "max": high}))

    lines += [
        "",
        "TOUCH",
        "Each patch reports two forces in newtons: touch_<patch> pressing into it, shear_<patch> dragging along it.",
        *_finger_patches(body),
        "Each sole is split into heel and toe halfway along the foot; the torso into chest and back, and the",
        "pelvis into front and back, at their centre of mass. Every other patch covers all of its links.",
    ]
    for patch in body.touch_patches:
        entry = {"patch": patch.name, "links": sorted(model.body(i).name for i in patch.bodies)}
        if patch.split:
            entry["part"] = "x below split" if patch.rear else "x above split"
            entry["split_x_in_link_frame"] = round(patch.split[1], 3)
        lines.append(json.dumps(entry))

    position, target = (turn @ point for point in outside_view(body.height))
    lines += [
        "",
        "CAMERAS",
        "Two cameras. The head camera is in the face, at eye height. It looks straight along the head's forward",
        f"axis (+x of the link) and turns only when {_what_turns_the_head(body)} turns it.",
        json.dumps(
            {
                "link": body.robot.head,
                "pos": list(body.robot.face),
                "looks": "straight forward along +x of the link",
                "vertical_fov_deg": body_module.CAMERA_FOVY,
                "image_px": [body_module.CAMERA_WIDTH, body_module.CAMERA_HEIGHT],
            }
        ),
        f"The outside camera is a third-person view from the front left and above, about {np.linalg.norm(position - target):.1f} m away, showing your",
        "whole body and what is around it. It follows your pelvis as you move, keeping the same offset from it,",
        "but never turns or tilts: it always looks the same way in the world. watch(camera=\"outside\", zoom=...)",
        "zooms it in, and it stays zoomed until you change it.",
        json.dumps(
            {
                "camera": body_module.OUTSIDE_CAMERA,
                "pos_from_pelvis_world_axes": _round(position),
                "looks_at_from_pelvis_world_axes": _round(target),
                "vertical_fov_deg_at_zoom_1": body_module.OUTSIDE_FOVY,
                "zoom": list(body_module.OUTSIDE_ZOOM),
                "image_px": [body_module.CAMERA_WIDTH, body_module.CAMERA_HEIGHT],
            }
        ),
    ]
    return "\n".join(lines)
