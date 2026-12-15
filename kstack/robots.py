"""The robots: what kstack cannot work out from a robot's URDF by itself.

A robot is a URDF in models/ and a short description here: which links are the
pelvis, torso, head, knees, elbows and feet, where its face is, and which hands
it comes with. Everything else (joints, limits, motors, skin, standing height,
what the agent is told) is worked out from the URDF in body.py. To add a robot,
put its files in models/ and describe it in ROBOTS; nothing else changes.

Link names with {side} are there twice, for left and right.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import DATA

SIDES = ("left", "right")


@dataclass(frozen=True)
class Motor:
    """A joint's default motor and dynamics."""

    stiffness: float  # Nm/rad, or N/m for a finger that slides
    armature: float
    damping: float
    frictionloss: float
    dampratio: float


@dataclass(frozen=True)
class Hand:
    label: str  # on the console's page
    words: str  # what the agent is told it has two of
    urdf: str  # the robot's URDF with this hand on it
    palm: str  # the link the fingers hang from, or the whole hand if they do not move
    fingers: dict[str, str] = field(default_factory=dict)  # name -> its first link
    motor: Callable[[str, float, bool], Motor] | None = None  # (joint, rated torque, slides) -> its motor
    excludes: tuple[tuple[str, str], ...] = ()  # pairs of its links that touch at rest, without the side
    pads: str = ""  # links ending in this are soft fingertip pads


@dataclass(frozen=True)
class Robot:
    label: str
    folder: str  # in models/
    hands: dict[str, Hand]  # the first is the default
    head: str  # the link the head camera sits in
    face: tuple[float, float, float]  # the camera's place in that link: in the face, at eye height, 94% of standing height
    foot: str
    pelvis: str = "pelvis"
    torso: str = "torso_link"
    knee: str = "{side}_knee_link"
    elbow: str = "{side}_elbow_link"
    materials: bool = True  # False if the URDF's materials repeat and carry no colour: MuJoCo cannot read those

    def urdf(self, hand: Hand) -> Path:
        return DATA / "models" / self.folder / hand.urdf


# Sharpa Wave: stiffness and joint dynamics from Google's Menagerie model of the
# same hand (sharpa_wave), by joint kind.
SHARPA_DAMPRATIO = 0.9
SHARPA_KINDS = {
    # kind: (stiffness Nm/rad, armature, damping, frictionloss)
    "CMC": (None, 0.00451, 4.2e-05, 0.132),  # thumb base; stiffness set per axis below
    "PCMC": (1.38, 0.000136, 4.2e-05, 0.012),  # pinky base
    "MCP": (None, 0.00129, 2.38e-05, 0.07456),
    "PIP": (0.9, 0.000415, 4.06e-06, 0.01276),
    "DIP": (0.9, 2.42e-05, 1.21e-06, 0.00378738),
}
SHARPA_KP = {"thumb_CMC_FE": 6.95, "thumb_CMC_AA": 13.2, "thumb_MCP_FE": 4.76, "MCP_FE": 4.76, "MCP_AA": 6.62}
# Pairs of hand parts that touch at rest; the Menagerie hand model excludes them.
SHARPA_EXCLUDES = (
    ("hand_C_MC", "thumb_CMC_VL"), ("hand_C_MC", "thumb_MC"), ("hand_C_MC", "index_MCP_VL"),
    ("hand_C_MC", "middle_MCP_VL"), ("hand_C_MC", "ring_MCP_VL"), ("hand_C_MC", "pinky_MC"),
    ("hand_C_MC", "pinky_MCP_VL"), ("thumb_CMC_VL", "thumb_MC"), ("thumb_MC", "thumb_PP"),
    ("thumb_PP", "thumb_DP"), ("index_MCP_VL", "index_PP"), ("index_MCP_VL", "middle_MCP_VL"),
    ("index_PP", "index_MP"), ("index_MP", "index_DP"), ("middle_MCP_VL", "middle_PP"),
    ("middle_MCP_VL", "ring_MCP_VL"), ("middle_PP", "middle_MP"), ("middle_MP", "middle_DP"),
    ("ring_MCP_VL", "ring_PP"), ("ring_MCP_VL", "pinky_MCP_VL"), ("ring_PP", "ring_MP"),
    ("ring_MP", "ring_DP"), ("pinky_MC", "pinky_MCP_VL"), ("pinky_MCP_VL", "pinky_PP"),
    ("pinky_PP", "pinky_MP"), ("pinky_MP", "pinky_DP"),
)  # fmt: skip


def sharpa_motor(joint: str, effort: float, slides: bool) -> Motor:
    part = joint.split("_", 1)[1].removesuffix("_joint")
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
    kp, armature, damping, friction = SHARPA_KINDS[kind]
    if kp is None:
        kp = SHARPA_KP.get(part) or SHARPA_KP[part.split("_", 1)[1]]
    return Motor(kp, armature, damping, friction, SHARPA_DAMPRATIO)


def plain_motor(joint: str, effort: float, slides: bool) -> Motor:
    """For hands whose maker publishes no motor data: full torque at 0.1 rad of error, like
    the body's joints, or at 5 mm for a finger that slides. The armature and friction are ours."""
    if slides:
        return Motor(effort / 0.005, armature=0.1, damping=0.0, frictionloss=0.02 * effort, dampratio=1.0)
    return Motor(effort / 0.1, armature=0.001, damping=0.0, frictionloss=0.02 * effort, dampratio=1.0)


RIGID = "rigid hands whose fingers do not move"

ROBOTS = {
    "h2_plus": Robot(
        label="Unitree H2 Plus",
        folder="unitree_h2_plus",
        head="head_yaw_link",
        face=(0.10, 0.0, 0.0),
        foot="{side}_ankle_pitch_link",
        materials=False,
        hands={
            "sharpa": Hand(
                label="Sharpa Wave, five fingers",
                words="five-finger hands",
                urdf="H2_Plus.urdf",
                palm="{side}_hand_C_MC",
                fingers={
                    "thumb": "{side}_thumb_CMC_VL", "index": "{side}_index_MCP_VL", "middle": "{side}_middle_MCP_VL",
                    "ring": "{side}_ring_MCP_VL", "pinky": "{side}_pinky_MC",
                },
                motor=sharpa_motor,
                excludes=SHARPA_EXCLUDES,
                pads="_elastomer",
            ),
        },
    ),
    "h2": Robot(
        label="Unitree H2",
        folder="unitree_h2",
        head="head_yaw_link",
        face=(0.11, 0.0, 0.0),
        foot="{side}_ankle_pitch_link",
        hands={"rigid": Hand("Rigid, no moving fingers", RIGID, "H2.urdf", "{side}_hand_link")},
    ),
    "g1": Robot(
        label="Unitree G1",
        folder="unitree_g1",
        head="head_link",
        face=(0.08, 0.0, 0.45),
        foot="{side}_ankle_roll_link",
        hands={
            "dex3": Hand(
                label="Dex3, three fingers",
                words="three-finger hands",
                urdf="g1_29dof_with_hand_rev_1_0.urdf",
                palm="{side}_hand_palm_link",
                fingers={
                    "thumb": "{side}_hand_thumb_0_link", "index": "{side}_hand_index_0_link",
                    "middle": "{side}_hand_middle_0_link",
                },
                motor=plain_motor,
            ),
            "dex1": Hand(
                label="Dex1, gripper",
                words="two-finger grippers",
                urdf="g1_29dof_mode_15_with_dex1_1.urdf",
                palm="{side}_dex1_base_link",
                fingers={"finger_1": "{side}_dex1_finger_link_1", "finger_2": "{side}_dex1_finger_link_2"},
                motor=plain_motor,
            ),
            "rigid": Hand("Rigid, no moving fingers", RIGID, "g1_29dof_rev_1_0.urdf", "{side}_rubber_hand"),
        },
    ),
}  # fmt: skip
DEFAULT_ROBOT = "h2_plus"


def pick(robot: str = DEFAULT_ROBOT, hands: str | None = None) -> tuple[Robot, Hand]:
    """The robot and its hand by name; without a hand, the robot's first one."""
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot {robot!r}; there are {', '.join(ROBOTS)}")
    offered = ROBOTS[robot].hands
    hands = hands or next(iter(offered))
    if hands not in offered:
        raise ValueError(f"the {ROBOTS[robot].label} has no {hands!r} hands; it has {', '.join(offered)}")
    return ROBOTS[robot], offered[hands]
