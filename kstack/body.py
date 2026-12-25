"""The body: any robot in robots.py, as a MuJoCo model with motors, touch and cameras.

Loads the maker's published URDF (models/) and edits it in memory only. The
file on disk stays exactly as its maker ships it. Two forms:

- upper: the pelvis is pinned in space and the legs are frozen, leaving the
  waist, neck, arms and hands. Nothing to balance.
- full: the whole humanoid, standing free on its feet. Nothing holds it up, so
  it can fall.

The URDFs have no motors. Every joint gets a position actuator here, with the
URDF's own torque and speed limits. Which links are a leg, an arm, a finger or a
patch of skin is worked out by walking the robot's links (Anatomy); nothing here
knows which robot it is.
"""

import math
import re
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from functools import cached_property
from typing import Callable

import mujoco
import numpy as np

from .robots import DEFAULT_ROBOT, SIDES, Motor, Hand, Robot, pick

FREE_JOINT = "floating_base_joint"

# Body joints: each reaches its rated torque (the URDF's effort) when it is
# FULL_TORQUE_ERROR away from its target, and is critically damped. Big motors
# are stiff, small ones soft, as on the real robot.
FULL_TORQUE_ERROR = 0.1  # radians, about 6 degrees
BODY_DAMPRATIO = 1.0
BODY_ARMATURE = 0.01
BODY_FRICTIONLOSS = 0.3

# The camera sits in the face at human eye height (about 94% of standing
# height) and looks straight along the head's forward axis. It turns only when
# the neck or body turns it.
CAMERA_NAME = "head"
CAMERA_FOVY = 100.0  # vertical; 640x480 makes it about 115 deg across, like two human eyes
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480

# A second camera outside the body: a third-person view from the front left and
# above, so the agent can see its whole body and what is around it. It follows
# the pelvis's position as the robot moves, but never turns or tilts with it.
# These are for a pelvis 1.04 m up; a smaller robot gets the same view from closer.
OUTSIDE_CAMERA = "outside"
OUTSIDE_POS = (1.9, 1.9, 2.1)  # world metres, with the robot at its starting place
OUTSIDE_TARGET = (0.25, 0.0, 0.85)  # the point it looks at, also in world metres
OUTSIDE_PELVIS_HEIGHT = 1.04
OUTSIDE_FOVY = 60.0
# The agent may zoom the outside camera in, like a lens, and it stays zoomed until
# it changes it. The head camera is its eyes, and eyes don't zoom.
OUTSIDE_ZOOM = (1.0, 3.0)  # smallest and largest
CAMERAS = (CAMERA_NAME, OUTSIDE_CAMERA)


@dataclass(frozen=True)
class Joint:
    """One joint. Values are in degrees and Nm, or in mm and N for a joint that slides."""

    name: str  # the model's name without the "_joint" suffix
    lower: float
    upper: float
    max_velocity: float  # the motor's top speed, per second
    qpos_adr: int
    dof_adr: int
    actuator: int
    max_torque: float  # the motor's rating
    stiffness: float  # default, torque per unit of angle
    damping: float  # default, torque per unit of angle per second
    slides: bool = False

    @property
    def unit(self) -> str:
        return "mm" if self.slides else "deg"

    @property
    def force(self) -> str:
        return "N" if self.slides else "Nm"

    @property
    def scale(self) -> float:
        """How many of its units make one of MuJoCo's (a radian or a metre)."""
        return 1000.0 if self.slides else float(np.degrees(1.0))


# What the agent commands for every joint, over time, in the motion file. The
# angle channel goes by the joint's own name; the others add a suffix. The
# motor applies, capped at what it can give at its speed (see Body.command):
#   torque = stiffness * (angle target - angle) - damping * angular speed + torque
CHANNELS = ("angle", "stiffness", "damping", "torque")
MAX_GAIN_FACTOR = 4.0  # stiffness and damping go from 0 to this many times the default


@dataclass(frozen=True)
class Channel:
    name: str  # "right_elbow" for the angle, "right_elbow.torque" and so on for the rest
    lower: float
    upper: float
    unit: str
    clipped: bool  # a value outside [lower, upper] is clipped to it; otherwise the file is refused


# What a free-standing body senses about its own pelvis, as an IMU would.
BASE_NAMES = ("pelvis_roll", "pelvis_pitch", "pelvis_yaw", "pelvis_height")

# Touch: on each patch of skin, the contact force pressing into it and the force
# dragging along it (shear), in newtons. Each finger is split into its tip (the
# last bone and its pad) and its base (the rest), and each hand has a palm; each sole is split
# into heel and toe at the middle of the foot. The rest of the body is covered
# too: the head, the chest and back (the torso split front to back), the front
# and back of the pelvis, and on each side the upper arm, forearm, thigh and shin.
LIMBS = ("upper_arm", "forearm", "thigh", "shin")

# Which way gravity pulls, felt in each of these links: a unit vector in the
# link's own frame, (0, 0, -1) when the link is upright. Unlike roll, pitch and
# yaw it reads the same at every orientation, lying down included.
GRAVITY_PARTS = ("pelvis", "torso", "head", "left_palm", "right_palm", "left_foot", "right_foot")
GRAVITY_NAMES = tuple(f"gravity_{part}_{axis}" for part in GRAVITY_PARTS for axis in "xyz")


@dataclass(frozen=True)
class Anatomy:
    """Which link is what, found by walking up from the feet, palms and head."""

    parts: dict[str, str]  # each of GRAVITY_PARTS -> its link
    skin: dict[str, tuple[str, ...]]  # patch, before any split front to back -> its links
    fingers: frozenset[str]  # every link of every finger
    legs: frozenset[str]
    neck: tuple[str, ...]  # links from the torso's first child up to the head
    waist: tuple[str, ...]  # links from the pelvis's first child up to the torso
    arm: tuple[str, ...]  # the left one, from the torso's first child down to the palm


def _anatomy(spec: mujoco.MjSpec, robot: Robot, hand: Hand) -> Anatomy:
    parent = {body.name: body.parent.name for body in spec.bodies if body.parent is not None}
    moving = {joint.parent.name for joint in spec.joints}
    solid = {geom.parent.name for geom in spec.geoms if geom.contype}

    def down_to(link: str, top: str) -> tuple[str, ...]:
        """The links from just below `top` down to `link`."""
        chain = []
        while link != top:
            chain.append(link)
            link = parent[link]
        return tuple(reversed(chain))

    def below(top: str) -> set[str]:
        found = {top}
        for body in spec.bodies:  # parents come before their children
            if parent.get(body.name) in found:
                found.add(body.name)
        return found

    patch: dict[str, str | None] = {robot.pelvis: "pelvis", robot.torso: "torso"}
    parts = {"pelvis": robot.pelvis, "torso": robot.torso, "head": robot.head}
    waist, neck = down_to(robot.torso, robot.pelvis), down_to(robot.head, robot.torso)
    patch |= {link: None for link in waist if link != robot.torso} | {link: "head" for link in neck}
    fingers, legs = set(), set()
    for side in SIDES:
        foot, palm = robot.foot.format(side=side), hand.palm.format(side=side)
        knee, elbow = robot.knee.format(side=side), robot.elbow.format(side=side)
        leg, arm = down_to(foot, robot.pelvis), down_to(palm, robot.torso)
        patch |= {link: f"{side}_{'shin' if i >= leg.index(knee) else 'thigh'}" for i, link in enumerate(leg)}
        patch |= {link: f"{side}_{'forearm' if i >= arm.index(elbow) else 'upper_arm'}" for i, link in enumerate(arm)}
        patch |= {foot: f"{side}_foot", palm: f"{side}_palm"}
        parts |= {f"{side}_palm": palm, f"{side}_foot": foot}
        legs |= below(leg[0])
        for name, first in hand.fingers.items():
            finger = below(first.format(side=side))
            joints = [link for link in parent if link in finger and link in moving]  # root to tip
            tip = below(joints[-1])
            patch |= {link: f"{side}_{name}_{'tip' if link in tip else 'base'}" for link in finger}
            fingers |= finger

    skin: dict[str, list[str]] = {}
    for body in spec.bodies:
        link = body.name
        if link not in parent:
            continue
        named = link in patch
        if not named:  # a part fixed to a link shares its patch
            patch[link] = patch.get(parent[link])
        if patch[link] and (named or link in solid):
            skin.setdefault(patch[link], []).append(link)
    return Anatomy(
        parts, {name: tuple(links) for name, links in skin.items()}, frozenset(fingers), frozenset(legs), neck, waist, arm
    )


@dataclass(frozen=True)
class TouchPatch:
    name: str
    bodies: frozenset[int]
    split: tuple[int, float] | None = None  # (link, x in its frame): the rear part below, the front above
    rear: bool = False


@dataclass(frozen=True)
class Body:
    model: mujoco.MjModel
    joints: tuple[Joint, ...]
    base_adr: int | None = None  # where the free pelvis sits in qpos; None when pinned
    touch_patches: tuple[TouchPatch, ...] = ()
    robot: Robot | None = None
    hand: Hand | None = None
    anatomy: Anatomy | None = None
    height: float = 0.0  # of the pelvis at the start, metres

    @property
    def full(self) -> bool:
        return self.base_adr is not None

    def base(self, data: mujoco.MjData) -> np.ndarray | None:
        """Pelvis roll, pitch, yaw in degrees and height in metres, if it is free."""
        if self.base_adr is None:
            return None
        height = data.qpos[self.base_adr + 2]
        w, x, y, z = data.qpos[self.base_adr + 3 : self.base_adr + 7]
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array([*np.degrees([roll, pitch, yaw]), height])

    @property
    def names(self) -> list[str]:
        return [j.name for j in self.joints]

    @property
    def channels(self) -> list[Channel]:
        """Every commandable channel: all angles, then all stiffnesses, dampings, torques.

        Nothing a body would handle itself is refused: the motor's aim stops at the joint's
        limit, as a real robot's controller does, and any torque may be asked for, since the
        motor clips its output to its rating. Only stiffness and damping outside the range
        checked stable refuse the file."""
        inf = float("inf")
        out = [Channel(j.name, j.lower, j.upper, j.unit, clipped=True) for j in self.joints]
        for j in self.joints:
            out.append(Channel(f"{j.name}.stiffness", 0.0, MAX_GAIN_FACTOR * j.stiffness, f"{j.force}/{j.unit}", clipped=False))
        for j in self.joints:
            out.append(Channel(f"{j.name}.damping", 0.0, MAX_GAIN_FACTOR * j.damping, f"{j.force}*s/{j.unit}", clipped=False))
        for j in self.joints:
            out.append(Channel(f"{j.name}.torque", -inf, inf, j.force, clipped=True))
        return out

    def default_command(self, angles: np.ndarray) -> np.ndarray:
        """Hold `angles` with the default stiffness and damping and no extra torque."""
        n = len(self.joints)
        return np.concatenate(
            [angles, [j.stiffness for j in self.joints], [j.damping for j in self.joints], np.zeros(n)]
        )

    @property
    def finger_joints(self) -> list[bool]:
        """For each joint, whether it is a finger joint."""
        fingers = self.anatomy.fingers
        links = self.model.jnt_bodyid[self.model.actuator_trnid[[j.actuator for j in self.joints], 0]]
        return [self.model.body(link).name in fingers for link in links]

    @property
    def has_neck(self) -> bool:
        links = self.model.jnt_bodyid[self.model.actuator_trnid[:, 0]]
        return any(self.model.body(link).name in self.anatomy.neck for link in links)

    @property
    def pelvis(self) -> str:
        return self.anatomy.parts["pelvis"]

    @property
    def feet(self) -> tuple[str, ...]:
        return tuple(self.anatomy.parts[f"{side}_foot"] for side in SIDES)

    @property
    def touch_names(self) -> list[str]:
        """Each patch's pressing force, then its shear: touch_<patch>, shear_<patch>, ..."""
        out = []
        for p in self.touch_patches:
            out += [p.name, "shear_" + p.name.removeprefix("touch_")]
        return out

    def touch(self, data: mujoco.MjData) -> np.ndarray:
        """For each touch patch in newtons, in the order of touch_names: the size of the
        summed force pressing into it (along the contact normals) and of the summed force
        dragging along it (across them), from everything touching it, the robot's own
        body included."""
        press = np.zeros((len(self.touch_patches), 3))
        shear = np.zeros((len(self.touch_patches), 3))
        wrench = np.zeros(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            bodies = (self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2])
            hits = [k for k, p in enumerate(self.touch_patches) if p.bodies & set(bodies)]
            if not hits:
                continue
            mujoco.mj_contactForce(self.model, data, i, wrench)
            frame = contact.frame.reshape(3, 3)  # rows: the normal, then two tangents, in world axes
            normal, along = frame[0] * wrench[0], frame[1:].T @ wrench[1:3]
            for k in hits:
                patch = self.touch_patches[k]
                if patch.split:
                    foot, middle = patch.split
                    x = (contact.pos - data.xpos[foot]) @ data.xmat[foot].reshape(3, 3)[:, 0]
                    if (x < middle) != patch.rear:
                        continue
                sign = 1.0 if bodies[1] in patch.bodies else -1.0  # the force acts on geom2, its reaction on geom1
                press[k] += sign * normal
                shear[k] += sign * along
        return np.stack([np.linalg.norm(press, axis=1), np.linalg.norm(shear, axis=1)], axis=1).ravel()

    def gravity(self, data: mujoco.MjData) -> np.ndarray:
        """Which way gravity pulls in each of GRAVITY_PARTS: unit vectors, flattened."""
        down = np.array([0.0, 0.0, -1.0])
        return np.concatenate(
            [data.xmat[self.model.body(link).id].reshape(3, 3).T @ down for link in map(self.anatomy.parts.get, GRAVITY_PARTS)]
        )

    def measured(self, data: mujoco.MjData) -> np.ndarray:
        """Measured joint angles in degrees (mm if it slides), in joint order."""
        return data.qpos[[j.qpos_adr for j in self.joints]] * [j.scale for j in self.joints]

    @cached_property
    def _motors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Each motor's actuator, joint speed address, rated torque and top speed (MuJoCo units)."""
        return (
            np.array([j.actuator for j in self.joints]),
            np.array([j.dof_adr for j in self.joints]),
            np.array([j.max_torque for j in self.joints]),
            np.array([j.max_velocity / j.scale for j in self.joints]),
        )

    def command(self, data: mujoco.MjData, values: np.ndarray) -> None:
        """Drive every motor: target angles (deg), stiffness (Nm/deg), damping
        (Nm*s/deg) and extra torque (Nm), one block of joints each, in channel order.

        A motor gives its rated torque at rest, and less the faster it turns, down to
        none at its top speed from the URDF, as a real electric motor does (and a
        muscle). That only holds for torque that speeds the joint up: braking it always
        has the full rating."""
        actuators, dofs, rated, top = self._motors
        speed = data.qvel[dofs]
        left = rated * np.clip(1.0 - np.abs(speed) / top, 0.0, 1.0)
        self.model.actuator_forcerange[actuators, 0] = np.where(speed < 0, -left, -rated)
        self.model.actuator_forcerange[actuators, 1] = np.where(speed > 0, left, rated)
        n = len(self.joints)
        angle, stiffness, damping, torque = values[:n], values[n : 2 * n], values[2 * n : 3 * n], values[3 * n :]
        actuators = [j.actuator for j in self.joints]
        per_rad = np.array([j.scale for j in self.joints])
        self.model.actuator_gainprm[actuators, 0] = stiffness * per_rad
        self.model.actuator_biasprm[actuators, 0] = torque
        self.model.actuator_biasprm[actuators, 1] = -stiffness * per_rad
        self.model.actuator_biasprm[actuators, 2] = -damping * per_rad
        data.ctrl[actuators] = angle / per_rad


def _urdf_text(robot: Robot, hand: Hand) -> tuple[str, dict[str, tuple[float, float]]]:
    """The URDF as MuJoCo can read it, and each joint's (torque, speed) limit.

    In-memory edits only: point MuJoCo at the mesh folder, keep visual meshes,
    use the STL twin of each Collada visual (MuJoCo cannot read Collada), and
    drop the materials if they are Collada's."""
    path = robot.urdf(hand)
    text = path.read_text()
    limits = {
        joint.get("name"): (float(limit.get("effort")), float(limit.get("velocity")))
        for joint in ElementTree.fromstring(text).findall("joint")
        if (limit := joint.find("limit")) is not None
    }
    text = re.sub(r"<mujoco>.*?</mujoco>", "", text, flags=re.S)
    compiler = f'<compiler meshdir="{path.parent}" strippath="false" discardvisual="false" fusestatic="false"/>'
    text = re.sub(r"(<robot[^>]*>)", lambda tag: f"{tag[1]}<mujoco>{compiler}</mujoco>", text, count=1)
    text = re.sub(r'filename="([^"]+)\.dae"', r'filename="\1.stl"', text)
    if not robot.materials:
        text = re.sub(r"<material[^>]*/>", "", text)
        text = re.sub(r"<material[^>]*>.*?</material>", "", text, flags=re.S)
    return text, limits


def _add_stage(spec: mujoco.MjSpec) -> None:
    """A floor and a light, so the body is visible. The URDF has neither."""
    spec.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.2, 0.3, 0.4],  # dark blue, so a light robot stands out against it
        rgb2=[0.1, 0.2, 0.3],
        markrgb=[0.8, 0.8, 0.8],
        width=300,
        height=300,
    )
    spec.add_texture(
        name="sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.93, 0.94, 0.96],
        rgb2=[0.70, 0.76, 0.84],
        width=256,
        height=1536,
    )
    floor = spec.add_material(name="floor", texrepeat=[5, 5], texuniform=True)  # as MuJoCo Menagerie's floor
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[10, 10, 0.05],
        material="floor",
    )
    spec.worldbody.add_light(pos=[1.5, -1.0, 3.0], dir=[-0.4, 0.3, -1.0], diffuse=[0.7, 0.7, 0.7])
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    spec.visual.rgba.haze = [0.93, 0.94, 0.96, 1]


def _add_outside_camera(spec: mujoco.MjSpec, pelvis: str, height: float) -> None:
    """The third-person view: follows the pelvis's position, keeps its own direction."""
    position, target = outside_view(height)
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    spec.body(pelvis).add_camera(
        name=OUTSIDE_CAMERA,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        pos=list(position),
        xyaxes=[*right, *up],
        fovy=OUTSIDE_FOVY,
    )


def outside_view(height: float) -> tuple[np.ndarray, np.ndarray]:
    """Where the outside camera is and the point it looks at, from a pelvis `height` up."""
    size = height / OUTSIDE_PELVIS_HEIGHT
    down = [0.0, 0.0, OUTSIDE_PELVIS_HEIGHT]
    return (np.array(OUTSIDE_POS) - down) * size, (np.array(OUTSIDE_TARGET) - down) * size


def outside_fovy(zoom: float) -> float:
    """The outside camera's vertical view in degrees at `zoom`: everything looks `zoom` times bigger."""
    return math.degrees(2 * math.atan(math.tan(math.radians(OUTSIDE_FOVY) / 2) / zoom))


def _add_head_camera(spec: mujoco.MjSpec, robot: Robot) -> None:
    """The agent's eyes: in the face, looking straight ahead."""
    # MuJoCo cameras look along their -z: here x is right (-y), y is up (+z), z is back (-x).
    spec.body(robot.head).add_camera(
        name=CAMERA_NAME, pos=list(robot.face), xyaxes=[0, -1, 0, 0, 0, 1], fovy=CAMERA_FOVY
    )


def _set_up_hands(spec: mujoco.MjSpec, hand: Hand) -> None:
    """Soft fingertip pads, and no contact between hand parts that touch at rest."""
    for side in SIDES:
        for a, b in hand.excludes:
            spec.add_exclude(bodyname1=f"{side}_{a}", bodyname2=f"{side}_{b}")
    for geom in spec.geoms:
        if hand.pads and geom.contype and geom.parent.name.endswith(hand.pads):
            geom.solref = [0.06, 0.9]


def _make_solid(spec: mujoco.MjSpec, anatomy: Anatomy) -> None:
    """Some makers leave a part, like a rigid hand or the pelvis, without a collision
    shape, and it would pass through everything. Where a whole patch of skin has none,
    its visual meshes stand in."""
    for links in anatomy.skin.values():
        geoms = [geom for link in links for geom in spec.body(link).geoms]
        if not any(geom.contype for geom in geoms):
            for geom in geoms:
                geom.contype = geom.conaffinity = 1


def _add_motors(spec: mujoco.MjSpec, limits: dict[str, tuple[float, float]], hand: Hand, fingers: frozenset[str]) -> None:
    for joint in spec.joints:
        if joint.type not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        effort, _ = limits[joint.name]
        if joint.parent.name in fingers:
            motor = hand.motor(joint.name, effort, joint.type == mujoco.mjtJoint.mjJNT_SLIDE)
            joint.damping[0] = motor.damping
        else:
            motor = Motor(effort / FULL_TORQUE_ERROR, BODY_ARMATURE, 0.0, BODY_FRICTIONLOSS, BODY_DAMPRATIO)
        joint.armature, joint.frictionloss = motor.armature, motor.frictionloss
        actuator = spec.add_actuator(name=joint.name, target=joint.name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.set_to_position(kp=motor.stiffness, dampratio=motor.dampratio)
        actuator.inheritrange = 1
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = [-effort, effort]


def _standing_height(spec: mujoco.MjSpec, feet: list[str]) -> float:
    """How high the pelvis is with the soles on the floor at the zero pose, to the next
    centimetre up, so the robot starts just clear of the floor."""
    model = spec.copy().compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lowest = min(_points(model, data, model.body(foot).id)[:, 2].min() for foot in feet)
    return math.ceil(-lowest * 100) / 100


def _points(model: mujoco.MjModel, data: mujoco.MjData, link: int) -> np.ndarray:
    """The outline of a link's collision shapes, in world axes: mesh corners, or the
    corners of the box around a plain shape."""
    out = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != link or not model.geom_contype[geom]:
            continue
        mesh = model.geom_dataid[geom]
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            start = model.mesh_vertadr[mesh]
            corners = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        else:
            centre, half = model.geom_aabb[geom].reshape(2, 3)
            corners = centre + half * np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
        out.append(corners @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom])
    return np.concatenate(out)


def load_body(
    build_scene: Callable[[mujoco.MjSpec], None] | None = None,
    full: bool = False,
    robot: str = DEFAULT_ROBOT,
    hands: str | None = None,
    start: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Body:
    """Load a robot from robots.py, its pinned upper half or free-standing whole.
    `build_scene` may add objects around it. `start` is where it stands: x, y and
    heading in degrees."""
    robot, hand = pick(robot, hands)
    text, limits = _urdf_text(robot, hand)
    spec = mujoco.MjSpec.from_string(text)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    anatomy = _anatomy(spec, robot, hand)

    pelvis = spec.body(robot.pelvis)
    height = _standing_height(spec, [anatomy.parts[f"{side}_foot"] for side in SIDES])
    x, y, heading = start
    pelvis.pos = [x, y, height]
    pelvis.quat = [math.cos(math.radians(heading) / 2), 0, 0, math.sin(math.radians(heading) / 2)]
    if full:
        pelvis.add_freejoint(name=FREE_JOINT)
    else:
        for joint in list(spec.joints):
            if joint.parent.name in anatomy.legs:
                spec.delete(joint)

    _add_motors(spec, limits, hand, anatomy.fingers)
    _set_up_hands(spec, hand)
    _make_solid(spec, anatomy)
    _add_stage(spec)
    _add_head_camera(spec, robot)
    _add_outside_camera(spec, robot.pelvis, height)
    motors = len(spec.actuators)  # the robot's; a scene may bring its own after them, like a turntable's
    if build_scene:
        build_scene(spec)
    model = spec.compile()

    joints = []
    for actuator in range(motors):
        joint_id = model.actuator_trnid[actuator, 0]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        slides = model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_SLIDE
        per_unit = 0.001 if slides else np.radians(1.0)
        lower, upper = model.jnt_range[joint_id] * 1000 if slides else np.degrees(model.jnt_range[joint_id])
        joints.append(
            Joint(
                name=name.removesuffix("_joint"),
                lower=float(lower),
                upper=float(upper),
                max_velocity=float(limits[name][1] * 1000 if slides else np.degrees(limits[name][1])),
                qpos_adr=int(model.jnt_qposadr[joint_id]),
                dof_adr=int(model.jnt_dofadr[joint_id]),
                actuator=actuator,
                max_torque=float(model.actuator_forcerange[actuator, 1]),
                stiffness=float(model.actuator_gainprm[actuator, 0] * per_unit),
                damping=float(-model.actuator_biasprm[actuator, 2] * per_unit),
                slides=bool(slides),
            )
        )
    base_adr = int(model.jnt_qposadr[model.joint(FREE_JOINT).id]) if full else None
    return Body(model, tuple(joints), base_adr, _touch_patches(model, anatomy, hand), robot, hand, anatomy, height)


def _touch_patches(model: mujoco.MjModel, anatomy: Anatomy, hand: Hand) -> tuple[TouchPatch, ...]:
    patches = []

    def add(skin: str) -> None:
        if skin in anatomy.skin:
            patches.append(TouchPatch(f"touch_{skin}", frozenset(model.body(link).id for link in anatomy.skin[skin])))

    def add_split(skin: str, middle: float, rear: str, front: str) -> None:
        links = frozenset(model.body(link).id for link in anatomy.skin[skin])
        split = (model.body(anatomy.parts[skin]).id, middle)
        order = ((rear, True), (front, False)) if skin.endswith("foot") else ((front, False), (rear, True))
        for name, is_rear in order:
            patches.append(TouchPatch(f"touch_{name}", links, split, is_rear))

    for side in SIDES:
        for finger in hand.fingers:
            add(f"{side}_{finger}_tip")
            add(f"{side}_{finger}_base")
        add(f"{side}_palm")
    for side in SIDES:
        foot = model.body(anatomy.parts[f"{side}_foot"]).id
        add_split(f"{side}_foot", _sole_middle(model, foot), f"{side}_heel", f"{side}_toe")
    add("head")
    for part, front, rear in (("torso", "chest", "back"), ("pelvis", "pelvis_front", "pelvis_back")):
        middle = float(model.body_ipos[model.body(anatomy.parts[part]).id][0])  # front to back at the centre of mass
        add_split(part, middle, rear, front)
    for side in SIDES:
        for limb in LIMBS:
            add(f"{side}_{limb}")
    return tuple(patches)


def _sole_middle(model: mujoco.MjModel, foot: int) -> float:
    """Halfway along the foot's collision shape, front to back, in the foot's frame."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    xs = (_points(model, data, foot) - data.xpos[foot]) @ data.xmat[foot].reshape(3, 3)[:, 0]
    return float((xs.min() + xs.max()) / 2)
