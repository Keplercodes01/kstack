"""The agent's tools: the only way it reaches the robot.

    instructions()                 how to work: the rules, the file format, the feedback
    body()                         the body: links, joints, limits, motors, touch, camera
    look(since, command, fingers, camera)  what happened after `since`, now, seen
                                   through the head camera or the outside one
    where(angles)                  forward kinematics: where the hands, feet and camera
                                   would be for some joint angles; nothing moves

The agent moves the robot by editing `motion.traj` in its workspace with its own
file tools; saving puts it into effect. The world never waits for the agent.
`look` keeps no state between calls, so any number of agents can watch the same
robot. Feedback is raw: nothing here compares, scores or summarises.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .body import CAMERA_NAME, CAMERAS, FINGERS, FOOT, PALM, PELVIS
from .rollout import Rollout, frame_name
from .spec import body_spec
from .world import FRAME_PERIOD, KEEP_SECONDS, LOG_PERIOD, Frame, Moment, World, format_moments

DEFAULT_WINDOW = 100  # moments kept in the workspace's state.log; 10 seconds
MAX_FRAMES = 6  # head-camera frames in one reply
MOTION_FILE = "motion.traj"
STATE_LOG = "state.log"
FRAMES_DIR = "frames"

GUIDE = """\
INSTRUCTIONS
Be more instinctive. Don't overthink: move on your first good guess, watch what happens and correct it. A rough move now beats a careful plan later, because the world does not wait while you think.

Read the rest of this and follow it exactly. It is short on purpose.

You control {form}. It is a physics simulation that runs in real time and never pauses: not while you think, not while you write, not while you look. There are no ready-made actions like "wave" or "pick up". You move the robot the way you would write code: you write joint angles over time into a text file, the motion file, and the robot follows it while you watch what really happens and edit what is still to come.

THE RULES
1. The world never waits. Every look reply starts with "now <t> s": that is the time. Take it from your latest look, never from a file; state.log is only as fresh as your last look.
2. Saving the motion file is acting. Within about 0.2 s the robot heads for the new rows from where it is now: a row at now + 2 s means the joint starts moving at once and arrives 2 s from now.
3. Start soon. Put the first row a second or two after the latest "now". Never pad rows into the future to be safe: a row that has passed by the time your save lands is skipped, and the motion heads for the next one.
4. Edit, don't rewrite. Change the rows still to come and keep the ones that are right.
5. Cover your thinking. Stopping to think is itself a motion you predict. Before a long think, or when you are unsure what comes next, first save something safe for that time: a hold (the current values repeated a few seconds ahead), a stable repeat, or a harmless filler such as glancing around or scratching your head. Then think, and replace it once you have decided.
6. Keep looking. Call look(since=<latest now>) as soon as you have read a reply. Never wait or sleep for a motion to finish; you can only correct what you see.
7. Change course at once. When the plan is wrong, replace the rows still to come right away. Never wait for an old plan to play out.
8. End every plan in a pose that is safe to hold. When the rows run out, every joint holds its last target, so running out of plan should only ever mean a pause.
9. Measure your own delay. The gap between the "now" of two replies is how long your turn took; expect your saves to land about that late.
10. Nothing checks your work. Compare plan with real, and the pictures with what you expected. When they differ, work out why: a joint may have hit something, reached a limit, or be too weak for the load.
11. You choose what you see. look(camera="head") is your own eyes, the default; look(camera="outside") is a third-person view of your whole body from the front left and above. Each look shows one camera; switch whenever you like. In your own eyes a hand that covers an object may be in front of it or above it: when unsure where something is, look from outside, or move your head and look again.
12. where(angles) is forward kinematics. Give it joint angles and it tells you where your hands, fingertips, feet and camera would be, measured from your pelvis, without moving anything. Use it to check a pose before you write it, and to find out which way a joint turns.

HOW TO WORK
1. Call look() to see where your body is and, through your eyes or from outside, what is around you. Nothing tells you where things are; you find out by looking.
2. Call body() once before you plan. It describes your body: every link, joint axis and limit, the motors, the touch patches and the camera. Look things up in it when you need them.
3. Plan the whole task roughly, write it into the motion file and save. Rough is fine: you will correct it as it plays.
4. Look, compare, edit, and again, until the angles and pictures show that the request is done. Then tell the user what you did and what you saw.

The exact rules for the file, the feedback and where follow."""

UPPER_FORM = "the upper body of a humanoid robot: a waist, a neck, two arms and two five-finger hands"
FULL_FORM = (
    "a whole humanoid robot: two legs, a waist, a neck, two arms and two five-finger hands. Nothing holds it up; it "
    "stands on its own feet, and if you move carelessly it falls over"
)

RULES = """\
MOTION FILE RULES
Motion file: {motion_file}
Each row is: @ <seconds> <joint> <degrees> [<joint> <degrees> ...]     ('#' starts a comment)
- Times are absolute sim time in seconds, in increasing order. The current sim time is at the top of every look reply.
- Angles are absolute targets in degrees. List only the joints that change; every other joint holds its last target.
- Each joint's motor also takes <joint>.stiffness (Nm/deg), <joint>.damping (Nm*s/deg) and <joint>.torque (Nm), for example: @ 12.0 right_elbow.stiffness 0.5 right_elbow.torque 3. They follow the same rules as angles: absolute values, held until changed, changing in a straight line between rows. MOTORS in body() says what they do and their ranges.
- A joint moves at constant speed toward its next row's target and arrives exactly at that row's time. The move starts at the joint's previous row, or now if that row has passed, however long ago it was. To hold still and then move, repeat the old value at the time the move should start.
- Edit the file; do not write it again from scratch. Change the rows still to come and keep the ones that are right. Before you add a row, check each joint's previous row, since that is where its move starts.
- Rows whose time has passed have no effect: you may leave them or delete them. If a row passes while you are still writing, the motion goes on from where it is commanded now to the next row still to come.
- Plan as far ahead as the task needs; there is no limit.
- Every save is checked against the joint limits, speed limits and motor ranges. If a row fails, the file is not put into effect, the previous plan keeps playing, and your next look names the row and the reason.

FEEDBACK
look(since=<t>) returns everything that happened after sim time t; look() with no time returns only the current moment. Feedback is written like the motion file, with two lines for each 0.1 s:
    @ 12.1 plan right_elbow 30.0
    @ 12.1 real right_elbow 29.6 touch_right_index 1.2
plan is the angle the joint's motor was aiming for at that moment, read off your file between its rows. real is where the joint really was. A joint is listed on both lines whenever either value changed since the moment before, so the two always line up; anything not listed is as it was the last time it was listed. The first moment of every reply lists everything. A moment where nothing changed has no lines. {senses}
Lines starting with '#' say what became of a saved motion file: in effect, or refused and why.
Nothing is compared or interpreted for you.
Both cameras take a picture every {frame_s:g} s: "head" is what your eyes see, "outside" the third-person view. A reply carries up to {frames} pictures from the camera you chose, spread evenly over its span and ending with the latest; both are kept, so you can switch and still see the past from either.
Finger joints are left out unless you pass fingers=true; your fingers move and hold as commanded either way, and finger touch is always shown.
look reaches back {keep_min:g} minutes. The most recent {window} moments ({window_s:g} s) with every joint, and the pictures from the same span, are also written to disk at each look:
State log: {state_log}
Frames:    {frames_dir}

WHERE (forward kinematics)
where(angles) takes joint angles in degrees, for example {{"right_shoulder_pitch": -60, "right_elbow": 40}}, and computes where your body parts would be with those angles. Joints you leave out are where they were last measured; where() with no angles describes the body as it is now. Nothing moves and the clock is not involved. It only knows your body: it never tells you where anything else is.
Positions are in metres in your pelvis frame: x forward, y left, z up, from the pelvis origin. {pelvis_note}Each line names a part and gives its position; the palms also give the directions of their own x, y and z axes, and the camera the direction it looks in, as unit vectors in the same frame. The palm's axes are those of its link in body().

CONVERSATIONS
The world keeps running between the user's requests: the body's pose, the clock and the motion file all carry on. There is no reset.
When you start on a new request from the user, pass it word for word as `command` on your first look for it.
Do not save memory notes, lessons or anything else about this robot for later sessions, in your memory or anywhere else. Every session starts from these instructions alone."""

FULL_PELVIS = (
    "The pelvis frame tilts and turns with your pelvis; the pelvis roll, pitch, yaw and height in "
    "your feedback say how it sits in the world. "
)
UPPER_PELVIS = "Your pelvis is fixed, with the same axes as the world. "

FULL_SENSES = (
    "The real line also carries what the pelvis sensed: its roll, pitch and yaw in degrees and its "
    "height above the floor in metres. "
)
GRAVITY_SENSES = (
    "The real line also carries which way gravity pulls, felt in your pelvis, torso, head, palms and feet: "
    "gravity_<part>_x, _y and _z, a unit vector in that link's own frame (its x, y and z as in body()). "
    "(0, 0, -1) means the link is upright; it reads the same at every orientation, lying down included. "
)
TOUCH_SENSES = (
    "Touch is the force pressing on each patch of skin in newtons, from anything at all, your own body "
    "included. Your skin covers the whole body: each finger, palm, heel and toe, the head, chest, back, "
    "the front and back of the pelvis, and each upper arm, forearm, thigh and shin; the patches and the "
    "links they cover are listed under TOUCH in body()."
)


class Refused(Exception):
    """A tool call was refused. The message says why."""


@dataclass(frozen=True)
class Jpeg:
    data: bytes


Reply = list[str | Jpeg]


def fresh_workspace(workspace: Path) -> None:
    """Clear what an earlier run left behind: a new run starts with no motion file."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / MOTION_FILE).unlink(missing_ok=True)
    (workspace / STATE_LOG).unlink(missing_ok=True)
    (workspace / FRAMES_DIR).mkdir(exist_ok=True)
    for frame in (workspace / FRAMES_DIR).glob("*.jpg"):
        frame.unlink()


class Tools:
    def __init__(self, world: World, workspace: Path, rollout: Rollout | None = None, window: int = DEFAULT_WINDOW):
        self.world = world
        self.workspace = Path(workspace).resolve()
        self.rollout = rollout
        self.window = window
        self.state_log = self.workspace / STATE_LOG
        self.frames_dir = self.workspace / FRAMES_DIR
        body = world.body
        self._names = body.names
        self._body_joints = [i for i, finger in enumerate(body.finger_joints) if not finger]
        self._scratch = mujoco.MjData(body.model)  # for where(); the world's own data is never touched
        self._parts = _parts(body)

    def body(self) -> str:
        """The body description: reference data, looked up as needed."""
        return body_spec(self.world.body)

    def instructions(self) -> str:
        """The plain-English guide, the rules and the file formats. No body tables."""
        body = self.world.body
        rules = RULES.format(
            motion_file=self.world.motion_file,
            senses=(FULL_SENSES if body.full else "") + GRAVITY_SENSES + TOUCH_SENSES,
            frame_s=FRAME_PERIOD,
            frames=MAX_FRAMES,
            keep_min=KEEP_SECONDS / 60,
            window=self.window,
            window_s=self.window * LOG_PERIOD,
            state_log=self.state_log,
            frames_dir=self.frames_dir,
            pelvis_note=FULL_PELVIS if body.full else UPPER_PELVIS,
        )
        guide = GUIDE.format(form=FULL_FORM if body.full else UPPER_FORM)
        return "\n\n".join([guide, rules])

    def look(
        self, since: float | None = None, command: str = "", fingers: bool = False, camera: str = CAMERA_NAME
    ) -> Reply:
        if camera not in CAMERAS:
            raise Refused(f"camera must be one of {', '.join(CAMERAS)}, got {camera!r}")
        if since is not None:
            try:
                since = float(since)
            except (TypeError, ValueError):
                raise Refused(f"since must be a sim time in seconds, got {since!r}") from None
            if not math.isfinite(since):
                raise Refused(f"since must be a finite sim time, got {since}")
        view = self.world.view(since)
        if self.rollout:
            self.rollout.note_command(command, view.now)

        lines = [f"now {view.now:.1f} s."]
        if since is not None and since < view.oldest - LOG_PERIOD / 2:
            lines.append(f"Memory reaches back only to {view.oldest:.1f} s; that is where this starts.")
        if view.plan_end is not None:
            lines.append(f"The motion file has rows up to {view.plan_end:g} s still to come.")
        else:
            lines.append("No rows still to come: every joint holds its last target.")
        joints = None if fingers else self._body_joints
        body = self._rows(view.moments, view.notes, joints)
        text = "\n".join(lines) + ("\n" + body if body else "")

        reply: Reply = [text]
        for frame in _spread([f for f in view.frames if f.camera == camera], MAX_FRAMES):
            reply += [f"{camera} camera at t={frame.time:.1f} s", Jpeg(frame.jpeg)]
        self._write_workspace(view.now)
        return reply

    def where(self, angles: dict[str, float] | None = None) -> Reply:
        """Forward kinematics: where the body's parts would be for these joint angles."""
        body = self.world.body
        model, data = body.model, self._scratch
        degrees = self.world.view(None).moments[-1].real.copy()
        index = {name: i for i, name in enumerate(body.names)}
        for name, value in (angles or {}).items():
            if name not in index:
                raise Refused(f"unknown joint '{name}'")
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise Refused(f"the angle for {name} must be a number, got {value!r}") from None
            joint = body.joints[index[name]]
            if not joint.lower <= value <= joint.upper:
                raise Refused(
                    f"{name} {value:g} deg is outside its limits [{joint.lower:.4g}, {joint.upper:.4g}]"
                )
            degrees[index[name]] = value
        mujoco.mj_resetData(model, data)  # pelvis at its starting place, upright
        for joint, value in zip(body.joints, degrees):
            data.qpos[joint.qpos_adr] = np.radians(value)
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)

        pelvis = model.body(PELVIS).id
        origin, rotation = data.xpos[pelvis], data.xmat[pelvis].reshape(3, 3)

        def local(point):
            return (point - origin) @ rotation

        def numbers(values):
            return " ".join(f"{v + 0.0:.3f}" for v in np.round(values, 3))

        camera = model.camera(CAMERA_NAME).id
        looks = -data.cam_xmat[camera].reshape(3, 3)[:, 2] @ rotation  # cameras look along their -z
        lines = [
            "where, in the pelvis frame (metres; x forward, y left, z up):",
            f"head_camera {numbers(local(data.cam_xpos[camera]))} looks {numbers(looks)}",
        ]
        for name, link in self._parts:
            line = f"{name} {numbers(local(data.xpos[link]))}"
            if name.endswith(PALM):
                axes = data.xmat[link].reshape(3, 3).T @ rotation  # rows: the link's x, y, z
                line += " " + " ".join(f"{axis} {numbers(v)}" for axis, v in zip("xyz", axes))
            lines.append(line)
        return ["\n".join(lines)]

    def _rows(self, moments: list[Moment], notes, joints: list[int] | None) -> str:
        """Moments and notes in time order, the moments carrying on from each other."""
        body = self.world.body
        out, previous, i = [], None, 0
        for note in notes:
            upto = i
            while upto < len(moments) and moments[upto].time < note.time - 1e-6:
                upto += 1
            chunk = format_moments(body.names, moments[i:upto], body.touch_names, joints, previous)
            if chunk:
                out.append(chunk)
            if upto > i:
                previous = moments[upto - 1]
            i = upto
            out.append(f"# {note.time:.1f} {note.text}")
        chunk = format_moments(body.names, moments[i:], body.touch_names, joints, previous)
        if chunk:
            out.append(chunk)
        return "\n".join(out)

    def _write_workspace(self, now: float) -> None:
        """The last `window` moments with every joint, and their frames, on disk."""
        recent = self.world.view(now - self.window * LOG_PERIOD)
        body = self.world.body
        self.state_log.write_text(format_moments(body.names, recent.moments, body.touch_names) + "\n")
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        keep = {frame_name(frame.time, frame.camera): frame for frame in recent.frames}
        for path in self.frames_dir.glob("*.jpg"):
            if path.name not in keep:
                path.unlink()
        for name, frame in keep.items():
            path = self.frames_dir / name
            if not path.exists():
                path.write_bytes(frame.jpeg)


def _parts(body) -> list[tuple[str, int]]:
    """The links `where` reports, side by side: elbow, wrist, palm, fingertips, and the feet."""
    model = body.model
    names = {model.body(i).name for i in range(model.nbody)}
    parts = []
    for side in ("left", "right"):
        links = [f"{side}_elbow_link", f"{side}_wrist_yaw_link", f"{side}_{PALM}"]
        links += [f"{side}_{finger}_fingertip" for finger in FINGERS]
        if body.full:
            links.append(f"{side}_{FOOT}")
        parts += [(link, model.body(link).id) for link in links if link in names]
    return parts


def _spread(frames: list[Frame], limit: int) -> list[Frame]:
    """At most `limit` frames, evenly spread in order, always ending on the latest."""
    if len(frames) <= limit:
        return frames
    picks = np.linspace(0, len(frames) - 1, limit).round().astype(int)
    return [frames[i] for i in picks]
