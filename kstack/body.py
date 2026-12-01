"""The body: Unitree H2 Plus, with Sharpa Wave five-finger hands.

Loads Unitree's published URDF (models/unitree_h2_plus/) and edits it in memory
only. The file on disk stays exactly as Unitree ships it. Two forms:

- upper: the pelvis is pinned in space and the legs are frozen, leaving the
  waist, neck, two arms and two hands (63 joints). Nothing to balance.
- full: the whole humanoid, 75 joints, standing free on its feet. Nothing holds
  it up, so it can fall.

The URDF has no motors. Every joint gets a position actuator here, with the
URDF's own torque and speed limits.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "unitree_h2_plus"
MODEL_PATH = MODEL_DIR / "H2_Plus.urdf"

LEG_PARTS = ("hip", "knee", "ankle")
FREE_JOINT = "floating_base_joint"
PELVIS = "pelvis"
PELVIS_HEIGHT = 1.04  # metres: the soles sit 1.0385 m below the pelvis at the zero pose

# Body joints: each reaches its rated torque (the URDF's effort) when it is
# FULL_TORQUE_ERROR away from its target, and is critically damped. Big motors
# are stiff, small ones soft, as on the real robot.
FULL_TORQUE_ERROR = 0.1  # radians, about 6 degrees
BODY_DAMPRATIO = 1.0
BODY_ARMATURE = 0.01
BODY_FRICTIONLOSS = 0.3

# Finger joints: stiffness and joint dynamics from Google's Menagerie model of
# the same hand (sharpa_wave), by joint kind.
FINGER_DAMPRATIO = 0.9
FINGER_KINDS = {
    # kind: (stiffness Nm/rad, armature, damping, frictionloss)
    "CMC": (None, 0.00451, 4.2e-05, 0.132),  # thumb base; stiffness set per axis below
    "PCMC": (1.38, 0.000136, 4.2e-05, 0.012),  # pinky base
    "MCP": (None, 0.00129, 2.38e-05, 0.07456),
    "PIP": (0.9, 0.000415, 4.06e-06, 0.01276),
    "DIP": (0.9, 2.42e-05, 1.21e-06, 0.00378738),
}
FINGER_KP = {"thumb_CMC_FE": 6.95, "thumb_CMC_AA": 13.2, "thumb_MCP_FE": 4.76, "MCP_FE": 4.76, "MCP_AA": 6.62}

# Pairs of hand parts that touch at rest; the Menagerie hand model excludes them.
HAND_EXCLUDES = [
    ("hand_C_MC", "thumb_CMC_VL"), ("hand_C_MC", "thumb_MC"), ("hand_C_MC", "index_MCP_VL"),
    ("hand_C_MC", "middle_MCP_VL"), ("hand_C_MC", "ring_MCP_VL"), ("hand_C_MC", "pinky_MC"),
    ("hand_C_MC", "pinky_MCP_VL"), ("thumb_CMC_VL", "thumb_MC"), ("thumb_MC", "thumb_PP"),
    ("thumb_PP", "thumb_DP"), ("index_MCP_VL", "index_PP"), ("index_MCP_VL", "middle_MCP_VL"),
    ("index_PP", "index_MP"), ("index_MP", "index_DP"), ("middle_MCP_VL", "middle_PP"),
    ("middle_MCP_VL", "ring_MCP_VL"), ("middle_PP", "middle_MP"), ("middle_MP", "middle_DP"),
    ("ring_MCP_VL", "ring_PP"), ("ring_MCP_VL", "pinky_MCP_VL"), ("ring_PP", "ring_MP"),
    ("ring_MP", "ring_DP"), ("pinky_MC", "pinky_MCP_VL"), ("pinky_MCP_VL", "pinky_PP"),
    ("pinky_PP", "pinky_MP"), ("pinky_MP", "pinky_DP"),
]

# The camera sits in the face at human eye height (about 94% of standing
# height) and looks straight along the head's forward axis. It turns only when
# the neck or body turns it.
CAMERA_NAME = "head"
CAMERA_LINK = "head_yaw_link"
CAMERA_POS = [0.10, 0.0, 0.0]  # metres, in the head link's frame: on the face surface
CAMERA_FOVY = 100.0  # vertical; 640x480 makes it about 115 deg across, like two human eyes
CAMERA_WIDTH, CAMERA_HEIGHT = 640, 480

# A second camera outside the body: a third-person view from the front left and
# above, so the agent can see its whole body and what is around it. It follows
# the pelvis's position as the robot moves, but never turns or tilts with it.
OUTSIDE_CAMERA = "outside"
OUTSIDE_POS = (1.9, 1.9, 2.1)  # world metres, with the robot at its starting place
OUTSIDE_TARGET = (0.25, 0.0, 0.85)  # the point it looks at, also in world metres
OUTSIDE_FOVY = 60.0
CAMERAS = (CAMERA_NAME, OUTSIDE_CAMERA)


@dataclass(frozen=True)
class Joint:
    name: str  # the model's name without the "_joint" suffix
    lower: float  # degrees
    upper: float  # degrees
    max_velocity: float  # degrees per second
    qpos_adr: int
    actuator: int
    max_torque: float  # Nm, the motor's rating
    stiffness: float  # default, Nm per degree
    damping: float  # default, Nm per degree per second


# What the agent commands for every joint, over time, in the motion file. The
# angle channel goes by the joint's own name; the others add a suffix. The
# motor applies, capped at its rating:
#   torque = stiffness * (angle target - angle) - damping * angular speed + torque
CHANNELS = ("angle", "stiffness", "damping", "torque")
MAX_GAIN_FACTOR = 4.0  # stiffness and damping go from 0 to this many times the default


@dataclass(frozen=True)
class Channel:
    name: str  # "right_elbow" for the angle, "right_elbow.torque" and so on for the rest
    lower: float
    upper: float
    max_velocity: float  # fastest allowed change per second; infinite if unlimited
    unit: str


# What a free-standing body senses about its own pelvis, as an IMU would.
BASE_NAMES = ("pelvis_roll", "pelvis_pitch", "pelvis_yaw", "pelvis_height")

# Touch: on each patch of skin, the contact force pressing into it and the force
# dragging along it (shear), in newtons. Each finger is split into its tip (the
# last bone and its pad) and its base (the rest), and each hand has a palm; each sole is split
# into heel and toe at the middle of the foot. The rest of the body is covered
# too: the head, the chest and back (the torso split front to back), the front
# and back of the pelvis, and on each side the upper arm, forearm, thigh and shin.
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGERTIP_LINKS = ("DP", "elastomer", "fingertip")  # a finger's links from the last joint out
PALM = "hand_C_MC"
FOOT = "ankle_pitch_link"
TORSO = "torso_link"
HEAD = "head_yaw_link"
LIMB_PATCHES = {  # patch -> the links it covers, on each side
    "upper_arm": ("shoulder_pitch_link", "shoulder_roll_link", "shoulder_yaw_link"),
    "forearm": ("elbow_link", "wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link"),
    "thigh": ("hip_pitch_link", "hip_roll_link", "hip_yaw_link"),
    "shin": ("knee_link", "ankle_roll_link"),
}

# Which way gravity pulls, felt in each of these links: a unit vector in the
# link's own frame, (0, 0, -1) when the link is upright. Unlike roll, pitch and
# yaw it reads the same at every orientation, lying down included.
GRAVITY_PARTS = (
    ("pelvis", PELVIS),
    ("torso", TORSO),
    ("head", HEAD),
    ("left_palm", f"left_{PALM}"),
    ("right_palm", f"right_{PALM}"),
    ("left_foot", f"left_{FOOT}"),
    ("right_foot", f"right_{FOOT}"),
)
GRAVITY_NAMES = tuple(f"gravity_{part}_{axis}" for part, _ in GRAVITY_PARTS for axis in "xyz")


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
        """Every commandable channel: all angles, then all stiffnesses, dampings, torques."""
        out = [Channel(j.name, j.lower, j.upper, j.max_velocity, "deg") for j in self.joints]
        inf = float("inf")
        for j in self.joints:
            out.append(Channel(f"{j.name}.stiffness", 0.0, MAX_GAIN_FACTOR * j.stiffness, inf, "Nm/deg"))
        for j in self.joints:
            out.append(Channel(f"{j.name}.damping", 0.0, MAX_GAIN_FACTOR * j.damping, inf, "Nm*s/deg"))
        for j in self.joints:
            out.append(Channel(f"{j.name}.torque", -j.max_torque, j.max_torque, inf, "Nm"))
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
        return [_finger(j.name) is not None for j in self.joints]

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
        """Which way gravity pulls in each of GRAVITY_PARTS' links: unit vectors, flattened."""
        down = np.array([0.0, 0.0, -1.0])
        return np.concatenate(
            [data.xmat[self.model.body(link).id].reshape(3, 3).T @ down for _, link in GRAVITY_PARTS]
        )

    def measured(self, data: mujoco.MjData) -> np.ndarray:
        """Measured joint angles in degrees, in joint order."""
        return np.degrees(data.qpos[[j.qpos_adr for j in self.joints]])

    def command(self, data: mujoco.MjData, values: np.ndarray) -> None:
        """Drive every motor: target angles (deg), stiffness (Nm/deg), damping
        (Nm*s/deg) and extra torque (Nm), one block of joints each, in channel order."""
        n = len(self.joints)
        angle, stiffness, damping, torque = values[:n], values[n : 2 * n], values[2 * n : 3 * n], values[3 * n :]
        actuators = [j.actuator for j in self.joints]
        per_rad = np.degrees(1.0)
        self.model.actuator_gainprm[actuators, 0] = stiffness * per_rad
        self.model.actuator_biasprm[actuators, 0] = torque
        self.model.actuator_biasprm[actuators, 1] = -stiffness * per_rad
        self.model.actuator_biasprm[actuators, 2] = -damping * per_rad
        data.ctrl[actuators] = np.radians(angle)


def _urdf_text() -> tuple[str, dict[str, tuple[float, float]]]:
    """The URDF as MuJoCo can read it, and each joint's (torque, speed) limit.

    In-memory edits only: point MuJoCo at the mesh folder, keep visual meshes,
    use the STL twin of each Collada visual (MuJoCo cannot read Collada), and
    drop the Collada material names, which repeat and carry no colour."""
    text = MODEL_PATH.read_text()
    limits = {
        name: (float(effort), float(velocity))
        for name, effort, velocity in re.findall(
            r'<joint name="([^"]+)" type="revolute">.*?effort="([^"]+)" velocity="([^"]+)"', text, re.S
        )
    }
    text = re.sub(
        r"<compiler[^>]*/>",
        f'<compiler meshdir="{MODEL_DIR}" strippath="false" discardvisual="false" fusestatic="false"/>',
        text,
    )
    text = re.sub(r'filename="([^"]+)\.dae"', r'filename="\1.stl"', text)
    text = re.sub(r"<material[^>]*/>", "", text)
    text = re.sub(r"<material[^>]*>.*?</material>", "", text, flags=re.S)
    return text, limits


def _finger(name: str) -> tuple[float, float, float, float] | None:
    """(stiffness, armature, damping, frictionloss) for a finger joint, else None."""
    part = name.split("_", 1)[1] if name.startswith(("left_", "right_")) else name
    if not part.startswith(("thumb", "index", "middle", "ring", "pinky")):
        return None
    if part == "pinky_CMC":
        kind = "PCMC"
    elif "CMC" in part:
        kind = "CMC"
    elif "MCP" in part:
        kind = "MCP"
    elif part.endswith("DIP"):
        kind = "DIP"
    else:  # PIP, and the thumb's single IP joint
        kind = "PIP"
    kp, armature, damping, friction = FINGER_KINDS[kind]
    if kp is None:
        kp = FINGER_KP.get(part) or FINGER_KP[part.split("_", 1)[1]]
    return kp, armature, damping, friction


def _add_stage(spec: mujoco.MjSpec) -> None:
    """A floor and a light, so the body is visible. The URDF has neither."""
    spec.add_texture(
        name="floor",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.82, 0.83, 0.85],
        rgb2=[0.74, 0.75, 0.78],
        width=256,
        height=256,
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
    floor = spec.add_material(name="floor", texrepeat=[4, 4])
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


def _add_outside_camera(spec: mujoco.MjSpec) -> None:
    """The third-person view: follows the pelvis's position, keeps its own direction."""
    position, target = np.array(OUTSIDE_POS), np.array(OUTSIDE_TARGET)
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    spec.body(PELVIS).add_camera(
        name=OUTSIDE_CAMERA,
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
        pos=list(position - [0.0, 0.0, PELVIS_HEIGHT]),
        xyaxes=[*right, *up],
        fovy=OUTSIDE_FOVY,
    )


def _add_head_camera(spec: mujoco.MjSpec) -> None:
    """The agent's eyes: in the face, looking straight ahead."""
    # MuJoCo cameras look along their -z: here x is right (-y), y is up (+z), z is back (-x).
    spec.body(CAMERA_LINK).add_camera(
        name=CAMERA_NAME, pos=CAMERA_POS, xyaxes=[0, -1, 0, 0, 0, 1], fovy=CAMERA_FOVY
    )


def _set_up_hands(spec: mujoco.MjSpec) -> None:
    """Contact settings from the Menagerie hand: soft fingertip pads, and no
    contact between hand parts that touch at rest."""
    for side in ("left", "right"):
        for a, b in HAND_EXCLUDES:
            spec.add_exclude(bodyname1=f"{side}_{a}", bodyname2=f"{side}_{b}")
    for geom in spec.geoms:
        if geom.contype and geom.parent.name.endswith("_elastomer"):
            geom.solref = [0.06, 0.9]


def _add_motors(spec: mujoco.MjSpec, limits: dict[str, tuple[float, float]], full: bool) -> None:
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        if not full and any(part in joint.name for part in LEG_PARTS):
            continue
        finger = _finger(joint.name)
        if finger:
            kp, joint.armature, joint.damping[0], joint.frictionloss = finger
            dampratio = FINGER_DAMPRATIO
        else:
            effort, _ = limits[joint.name]
            kp = effort / FULL_TORQUE_ERROR
            joint.armature, joint.frictionloss = BODY_ARMATURE, BODY_FRICTIONLOSS
            dampratio = BODY_DAMPRATIO
        effort, _ = limits[joint.name]
        actuator = spec.add_actuator(name=joint.name, target=joint.name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        actuator.set_to_position(kp=kp, dampratio=dampratio)
        actuator.inheritrange = 1
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = [-effort, effort]


def load_body(
    build_scene: Callable[[mujoco.MjSpec], None] | None = None, full: bool = False
) -> Body:
    """Load the body, pinned upper half or free-standing whole. `build_scene` may
    add objects around it."""
    text, limits = _urdf_text()
    spec = mujoco.MjSpec.from_string(text)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10

    pelvis = spec.body(PELVIS)
    pelvis.pos = [0, 0, PELVIS_HEIGHT]
    if full:
        pelvis.add_freejoint(name=FREE_JOINT)
    else:
        for joint in list(spec.joints):
            if any(part in joint.name for part in LEG_PARTS):
                spec.delete(joint)

    _add_motors(spec, limits, full)
    _set_up_hands(spec)
    _add_stage(spec)
    _add_head_camera(spec)
    _add_outside_camera(spec)
    if build_scene:
        build_scene(spec)
    model = spec.compile()

    joints = []
    for actuator in range(model.nu):
        joint_id = model.actuator_trnid[actuator, 0]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        lower, upper = np.degrees(model.jnt_range[joint_id])
        per_deg = np.radians(1.0)
        joints.append(
            Joint(
                name=name.removesuffix("_joint"),
                lower=float(lower),
                upper=float(upper),
                max_velocity=float(np.degrees(limits[name][1])),
                qpos_adr=int(model.jnt_qposadr[joint_id]),
                actuator=actuator,
                max_torque=float(model.actuator_forcerange[actuator, 1]),
                stiffness=float(model.actuator_gainprm[actuator, 0] * per_deg),
                damping=float(-model.actuator_biasprm[actuator, 2] * per_deg),
            )
        )
    base_adr = int(model.jnt_qposadr[model.joint(FREE_JOINT).id]) if full else None
    return Body(model=model, joints=tuple(joints), base_adr=base_adr, touch_patches=_touch_patches(model))


def _touch_patches(model: mujoco.MjModel) -> tuple[TouchPatch, ...]:
    names = [model.body(i).name for i in range(model.nbody)]
    patches = []
    for side in ("left", "right"):
        for finger in FINGERS:
            links = [(i, n) for i, n in enumerate(names) if n.startswith(f"{side}_{finger}_")]
            tip = frozenset(i for i, n in links if n.endswith(FINGERTIP_LINKS))
            base = frozenset(i for i, _ in links) - tip
            patches.append(TouchPatch(f"touch_{side}_{finger}_tip", tip))
            patches.append(TouchPatch(f"touch_{side}_{finger}_base", base))
        patches.append(TouchPatch(f"touch_{side}_palm", frozenset({model.body(f"{side}_{PALM}").id})))
    for side in ("left", "right"):
        foot = model.body(f"{side}_{FOOT}").id
        middle = _sole_middle(model, foot)
        for part in ("heel", "toe"):
            patches.append(
                TouchPatch(f"touch_{side}_{part}", frozenset({foot}), (foot, middle), part == "heel")
            )
    patches.append(TouchPatch("touch_head", frozenset({model.body(HEAD).id, model.body("head_pitch_link").id})))
    for link, front, rear in ((TORSO, "chest", "back"), (PELVIS, "pelvis_front", "pelvis_back")):
        body = model.body(link).id
        middle = float(model.body_ipos[body][0])  # front to back at the centre of mass
        for part, is_rear in ((front, False), (rear, True)):
            patches.append(TouchPatch(f"touch_{part}", frozenset({body}), (body, middle), is_rear))
    for side in ("left", "right"):
        for patch, links in LIMB_PATCHES.items():
            ids = frozenset(model.body(f"{side}_{link}").id for link in links)
            patches.append(TouchPatch(f"touch_{side}_{patch}", ids))
    return tuple(patches)


def _sole_middle(model: mujoco.MjModel, foot: int) -> float:
    """Halfway along the foot's collision shape, front to back, in the foot's frame."""
    xs = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != foot or not model.geom_contype[geom]:
            continue
        mesh = model.geom_dataid[geom]
        verts = model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
        xs.append((verts @ rotation.reshape(3, 3).T + model.geom_pos[geom])[:, 0])
    xs = np.concatenate(xs)
    return float((xs.min() + xs.max()) / 2)
