"""The agent's tools: the only way it reaches the robot.

    instructions()                 how to work: the rules, the file format, the feedback
    body()                         the body: links, joints, limits, motors, touch, camera
    look(since, command, fingers, camera, zoom)  what happened after `since`, now, seen
                                   through the head camera or the outside one, which zooms
    watch(on, camera)              watch mode: what happens reaches the agent by itself, a
                                   glimpse at a time, until it next saves the motion file

The agent moves the robot by editing `motion.traj` in its workspace with its own
file tools; saving puts it into effect. The world never waits for the agent.
`look` keeps no state between calls, so any number of agents can watch the same
robot; only the outside camera's zoom is kept, by the world, for all of them. Watch mode
needs a harness that can send the agent messages (the console, with Claude Code), which
asks for each `glimpse`; elsewhere `live` is off and the guide leaves it out. Feedback
is raw, and none of it is kept on disk: nothing here compares, scores or summarises.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .body import CAMERA_NAME, CAMERAS, OUTSIDE_CAMERA, OUTSIDE_ZOOM
from .rollout import Rollout
from .spec import body_spec
from .world import FRAME_PERIOD, KEEP_SECONDS, LOG_PERIOD, Frame, Moment, View, World, format_moments

MAX_FRAMES = 6  # head-camera frames in one reply
MOTION_FILE = "motion.traj"

GUIDE = """\
INSTRUCTIONS
Be more instinctive. Don't overthink: move on your first good guess, watch what happens and correct it. A rough move now beats a careful plan later, because the world does not wait while you think.

Read the rest of this and follow it exactly. It is short on purpose.

You control {form}. It is a physics simulation that runs in real time and never pauses: not while you think, not while you write, not while you look. There are no ready-made actions like "wave" or "pick up". You move the robot the way you would write code: you write joint angles over time into a text file, the motion file, and the robot follows it while you watch what really happens and edit what is still to come.

THE RULES
1. Be extremely fast. Don't sit idle. Treat idle as a crime. Don't think for too long planning. You might think you're going to do it better. You're not. You're wasting time if you're thinking longer than 5-10 s. Don't waste time and sit idle. This is the central rule. Work out everything with instinct, not by literally calculating things. Internalise properly, this is the most important rule.
2. Balance is paramount. If you lose balance in the deployment, you might fall over a kid, and we don't want that.
3. The world never waits. Every look and clock() reply starts with "now <t> s": that is the time. Take it from your latest reply.
4. Saving the motion file is acting. Within about 0.2 s the robot heads for the new rows from where it is now: a row at now + 2 s means the joint starts moving at once and arrives 2 s from now.
5. Start soon. Start every new motion with a new @ on a line of its own: it begins the moment your save lands, so none of it is lost while you think and write. Don't overplan and write extremely long sequences, and don't write extremely short ones either: write what comes next while the last part plays. Be instinctive, fix things as you move, and don't carry baggage. Never pad rows into the future to be safe. Only when something must happen at an exact moment, call clock() right before you write and give the time itself, like @ 14.2: a row that has passed by the time your save lands is skipped, and the motion heads for the next one.
6. Edit, don't rewrite. Change the rows still to come and keep the ones that are right.
{keep}
8. Change course at once. When the plan is wrong, delete the rows still to come right away and write a new @ with new ones. Never wait for an old plan to play out.
9. End every plan in a pose that is safe to hold. When the rows run out, every joint holds its last target, so running out of plan should only ever mean a pause.
10. Nothing checks your work. Compare plan with real, and the pictures with what you expected. When they differ, work out why: a joint may have hit something, reached a limit, or be too weak for the load.
11. You choose what you see. look(camera="head") is your own eyes, the default; look(camera="outside") is a third-person view of your whole body from the front left and above. look(camera="outside", zoom=2) zooms the outside view in, from 1 to 3, and it stays until you change it. Each look shows one camera; switch whenever you like. To see something more closely with your own eyes, move your body accordingly, because your eyes have no zoom. In your own eyes a hand that covers an object may be in front of it or above it: when unsure where something is, look from outside, or {move} and look again.
12. Never give up. You have no choice but to try: when something goes wrong, recover and try again.
13. Move from the instant you receive the message. Don't wait around for the perfect time. A human does something while planning instead of freezing; so do you.
14. Stay around. When someone asks you to do something for a long time, don't just write the end message and wait around. Keep at it like a true persistent agent, not a cut-off agent that just predicts and goes offline.

HOW TO WORK
1. Call look() to see where your body is and, through your eyes or from outside, what is around you. Nothing tells you where things are; you find out by looking.
2. Move right away, before you read or plan anything more: {first}. The look you just took lists your joints by name with their angles, which is enough for it. While it plays, call body() once. It describes your body: every link, joint axis and limit, the motors, the touch patches and the camera. Look things up in it when you need them.
{stance}{plan}. Plan the whole task roughly in your head, then write it into the motion file a part at a time, each starting with a new @, and save. Rough is fine: you will correct it as it plays.
{watch}. {loop}

The exact rules for the file and the feedback follow."""

KEEP_LOOKING = (
    "7. Keep looking. Call look(since=<latest now>) as soon as you have read a reply. Never wait or sleep for a "
    "motion to finish; you can only correct what you see."
)
LOOK_LOOP = (
    "Look, compare, write what comes next, and again, until the angles and pictures show that the request is done. "
    "Then tell the user what you did and what you saw."
)
KEEP_WATCHING = (
    "7. Watch while you act. The moment you are done writing, get into watch mode: call watch() and end your turn. "
    "You don't have to call look to see what is going on: what you feel and see then reaches you by itself, again "
    "and again, as it does for a human who watches while acting. If something goes wrong, instantly switch to "
    "writing: edit the motion file right away. Saving ends that watch, so call watch() again the moment you have saved. "
    "Never wait or sleep for a motion to finish."
)
WATCH_LOOP = (
    "Write, watch, write what comes next, and again, until the angles and pictures show that the request is done. "
    "Ending your turn in watch mode is not going offline: the next glimpse wakes you. When there is nothing to change, "
    "a word is enough, and you go on watching. When the request is done, call watch(on=False) and tell the user what "
    "you did and what you saw."
)

UPPER_FORM = "the upper body of a humanoid robot: a waist, {neck}two arms and two {hands}"
FULL_FORM = (
    "a whole humanoid robot: two legs, a waist, {neck}two arms and two {hands}. Nothing holds it up; it "
    "stands on its own feet, and if you move carelessly it falls over"
)

RULES = """\
MOTION FILE RULES
Motion file: {motion_file}
The file does not exist until you first write it.
Each row is: +<seconds> <joint> <degrees> [<joint> <degrees> ...]     ('#' starts a comment)
         or: @ <seconds> <joint> <degrees> [<joint> <degrees> ...]
A new motion:
    @
    +0.8 right_shoulder_pitch -90
    +0.5 right_elbow 45
- A @ alone on its line starts a motion as soon as it can: right after the rows before it, or the moment your save lands if those have passed. The world fills in the time, never in your file, and your next look says it: "@ is 15.3 s".
- + counts from the row before it: here the shoulder arrives 0.8 s after the start and the elbow 0.5 s after that.
- @ <seconds> is absolute sim time, the same clock as the feedback. Rows go in increasing order of time. The current sim time is at the top of every look reply.
- A @ that has begun keeps its time when you save again, as long as the row right after it is unchanged, so you can edit the rest of the motion while it plays. To do something again, or to go on after your rows have run out, add a new @ at the end; + rows added to a motion that is over have passed already.
- Angles are absolute targets in degrees. List only the joints that change; every other joint holds its last target.
- Each joint's motor also takes <joint>.stiffness (Nm/deg), <joint>.damping (Nm*s/deg) and <joint>.torque (Nm), for example: @ 12.0 right_elbow.stiffness 0.5 right_elbow.torque 3. They follow the same rules as angles: absolute values, held until changed, changing in a straight line between rows. MOTORS in body() says what they do and their ranges.
- You can speak aloud: say "<words>" in a row speaks them when that row's time comes, for example: @ 12.0 right_shoulder_pitch -60 say "this one?". A row may also hold only words: @ 13.5 say "got it". One say per row; starting a new one cuts off what you are still saying. The words may hold anything but a double quote; '#' inside them is not a comment.
{slides}- A joint moves at constant speed toward its next row's target and arrives exactly at that row's time. The move starts at the joint's previous row or at the @ before it, whichever is later, or now if that has passed, however long ago it was. To hold still and then move, repeat the old value at the time the move should start.
- Edit the file; do not write it again from scratch. Change the rows still to come and keep the ones that are right. Before you add a row, check each joint's previous row, since that is where its move starts.
- Rows whose time has passed have no effect: you may leave them or delete them. If a row passes while you are still writing, the motion goes on from where it is commanded now to the next row still to come.
- Plan as far ahead as the task needs; there is no limit.
- Every save is checked against the stiffness and damping ranges in MOTORS. If a row fails, the file is not put into effect, the previous plan keeps playing, and your next look names the row and the reason.

FEEDBACK
look(since=<t>) returns everything that happened after sim time t; look() with no time returns only the current moment. Feedback is written like the motion file, with two lines for each 0.1 s:
    @ 12.1 plan right_elbow 30.0
    @ 12.1 real right_elbow 29.6 touch_right_index_tip 1.2 shear_right_index_tip 0.4
plan is the angle the joint's motor was aiming for at that moment, read off your file between its rows. real is where the joint really was. A joint is listed on both lines whenever either value changed since the moment before, so the two always line up; anything not listed is as it was the last time it was listed. The first moment of every reply lists everything. A moment where nothing changed has no lines. {senses}
Lines starting with '#' say what became of a saved motion file (in effect, or refused and why) and what you said aloud, when you began saying it.
Nothing is compared or interpreted for you.
Both cameras take a picture every {frame_s:g} s: "head" is what your eyes see, "outside" the third-person view. A reply carries up to {frames} pictures from the camera you chose, spread evenly over its span and ending with the latest; both are kept, so you can switch and still see the past from either. Each outside picture says the zoom it was taken at; a new zoom shows from the next picture.
{fingers}look reaches back {keep_min:g} minutes.
{glimpses}
CONVERSATIONS
The world keeps running between the user's requests: the body's pose, the clock and the motion file all carry on. There is no reset.
When you start on a new request from the user, pass it word for word as `command` on your first look for it.
Do not save memory notes, lessons or anything else about this robot for later sessions, in your memory or anywhere else. Every session starts from these instructions alone."""

GLIMPSES = (
    'In watch mode the same feedback comes to you as messages, without a call. Each starts with "now <t> s", covers '
    "everything since the one before it, lists only what changed (the first lists everything), and carries the latest "
    'picture from the camera you chose: watch(camera="head") or watch(camera="outside"). It starts when you call '
    "watch() and ends when you save the motion file or call watch(on=False). These messages come from your body, not "
    "from the user.\n"
)

SLIDES = (
    "- Your gripper fingers slide instead of turning: their targets are in mm, not degrees, and their stiffness, "
    "damping and torque are in N/mm, N*s/mm and N.\n"
)
FINGERS = (
    "Finger joints are left out unless you pass fingers=true; your fingers move and hold as commanded either way, "
    "and finger touch is always shown.\n"
)

STANCE = (
    "3. Before anything else, get into a balanced stance. You start standing straight and stiff with your "
    "knees locked, which tips over easily. Bend your hips, knees and ankles a little so your weight sits low "
    "and centred between your feet. Let both arms hang down relaxed at your sides, as a person's do when "
    "they are doing nothing, and hold it. Do every task from this stance, and come back to it when "
    "you are done.\n"
)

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
    "Touch is felt on each patch of skin, from anything at all, your own body included, as two forces in "
    "newtons: touch_<patch> is the force pressing into the skin, shear_<patch> the force dragging along it. "
    "Your skin covers the whole body: {fingers}each palm, heel and toe, the head, chest, back, "
    "the front and back of the pelvis, and each upper arm, forearm, thigh and shin; the patches and the "
    "links they cover are listed under TOUCH in body()."
)


class Refused(Exception):
    """A tool call was refused. The message says why."""


@dataclass(frozen=True)
class Jpeg:
    data: bytes


Reply = list[str | Jpeg]


@dataclass
class Watch:
    """One spell of watch mode: from the agent's call to its next save."""

    camera: str
    since: float  # sim time the next glimpse starts from
    saved: tuple[int, int] | None  # the motion file as it was when the spell began
    previous: Moment | None = None  # the last moment shown, which the next glimpse carries on from


def fresh_workspace(workspace: Path) -> None:
    """Clear what an earlier run left behind: a new run starts with no motion file."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / MOTION_FILE).unlink(missing_ok=True)


class Tools:
    def __init__(self, world: World, workspace: Path, rollout: Rollout | None = None):
        self.world = world
        self.workspace = Path(workspace).resolve()
        self.rollout = rollout
        self.live = False  # can the harness send this agent glimpses? If not, there is no watch mode
        self.watching: Watch | None = None
        body = world.body
        self._names = body.names
        self._body_joints = [i for i, finger in enumerate(body.finger_joints) if not finger]

    def body(self) -> str:
        """The body description: reference data, looked up as needed."""
        return body_spec(self.world.body)

    def instructions(self) -> str:
        """The plain-English guide, the rules and the file formats. No body tables."""
        body = self.world.body
        bases = any(patch.name.endswith("_base") for patch in body.touch_patches)
        felt = "the tip and the base of each finger, " if bases else "each finger, " if body.hand.fingers else ""
        rules = RULES.format(
            motion_file=self.world.motion_file,
            senses=(FULL_SENSES if body.full else "") + GRAVITY_SENSES + TOUCH_SENSES.format(fingers=felt),
            slides=SLIDES if any(joint.slides for joint in body.joints) else "",
            fingers=FINGERS if body.hand.fingers else "",
            frame_s=FRAME_PERIOD,
            frames=MAX_FRAMES,
            keep_min=KEEP_SECONDS / 60,
            glimpses=GLIMPSES if self.live else "",
        )
        guide = GUIDE.format(
            form=(FULL_FORM if body.full else UPPER_FORM).format(neck="a neck, " if body.has_neck else "", hands=body.hand.words),
            move="move your head" if body.has_neck else "turn your body",
            first="start bending into the balanced stance of step 3" if body.full else "make a small first move towards what was asked",
            stance=STANCE if body.full else "",
            plan=4 if body.full else 3,
            watch=5 if body.full else 4,
            keep=KEEP_WATCHING if self.live else KEEP_LOOKING,
            loop=WATCH_LOOP if self.live else LOOK_LOOP,
        )
        return "\n\n".join([guide, rules])

    def clock(self) -> str:
        """The sim time, nothing else: to time the rows by, right before writing them."""
        return f"now {self.world.time:.1f} s."

    def look(
        self,
        since: float | None = None,
        command: str = "",
        fingers: bool = False,
        camera: str = CAMERA_NAME,
        zoom: float | None = None,
    ) -> Reply:
        _check_camera(camera)
        if zoom is not None:
            if camera != OUTSIDE_CAMERA:
                raise Refused(
                    "only the outside camera zooms: your eyes have no zoom, so to see something more closely, "
                    "move your body accordingly"
                )
            try:
                zoom = float(zoom)
            except (TypeError, ValueError):
                raise Refused(f"zoom must be a number, got {zoom!r}") from None
            low, high = OUTSIDE_ZOOM
            if not low <= zoom <= high:  # a NaN fails this too
                raise Refused(f"zoom must be from {low:g} to {high:g}, got {zoom:g}")
        if since is not None:
            try:
                since = float(since)
            except (TypeError, ValueError):
                raise Refused(f"since must be a sim time in seconds, got {since!r}") from None
            if not math.isfinite(since):
                raise Refused(f"since must be a finite sim time, got {since}")
        view = self.world.view(since)
        if zoom is not None:
            self.world.zoom_outside(zoom)
        if self.rollout:
            self.rollout.note_command(command, view.now)

        lines = _heading(view)
        if since is not None and since < view.oldest - LOG_PERIOD / 2:
            lines.insert(1, f"Memory reaches back only to {view.oldest:.1f} s; that is where this starts.")
        joints = None if fingers else self._body_joints
        body = self._rows(view.moments, view.notes, joints)
        text = "\n".join(lines) + ("\n" + body if body else "")

        reply: Reply = [text]
        for frame in _spread([f for f in view.frames if f.camera == camera], MAX_FRAMES):
            reply += _picture(frame)
        return reply

    def watch(self, on: bool = True, camera: str = CAMERA_NAME) -> str:
        """Get into watch mode, or out of it. What happens then is asked for with `glimpse`."""
        if not self.live:
            raise Refused("there is no watch mode here: use look")
        _check_camera(camera)
        now = self.world.time
        if not on:
            self.watching = None
            return f"now {now:.1f} s. No longer watching."
        self.watching = Watch(camera, now, self._saved())
        note = self.world.file_note()
        return f"now {now:.1f} s. Watching through the {camera} camera: end your turn, and what happens reaches you." + (
            f"\n# {note.time:.1f} {note.text}" if note else ""
        )

    def glimpse(self) -> Reply | None:
        """What happened since the last glimpse, with the latest picture. None when the agent is
        not watching or there is no new picture yet. A save since watch() ends the watch."""
        watch = self.watching
        if watch is None:
            return None
        if self._saved() != watch.saved:
            self.watching = None
            return None
        view = self.world.view(watch.since)
        frame = [f for f in view.frames if f.camera == watch.camera][-1]
        if frame.time <= watch.since or not view.moments:
            return None
        body = self._rows(view.moments, view.notes, self._body_joints, watch.previous)
        watch.since, watch.previous = view.now, view.moments[-1]
        return ["\n".join(_heading(view)) + ("\n" + body if body else ""), *_picture(frame)]

    def _saved(self) -> tuple[int, int] | None:
        """Tells one save of the motion file from another."""
        try:
            stat = Path(self.world.motion_file).stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def _rows(self, moments: list[Moment], notes, joints: list[int] | None, previous: Moment | None = None) -> str:
        """Moments and notes in time order, the moments carrying on from each other."""
        body = self.world.body
        out, i = [], 0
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


def _check_camera(camera: str) -> None:
    if camera not in CAMERAS:
        raise Refused(f"camera must be one of {', '.join(CAMERAS)}, got {camera!r}")


def _heading(view: View) -> list[str]:
    if view.plan_end is None:
        ahead = "No rows still to come: every joint holds its last target."
    else:
        ahead = f"The motion file has rows up to {view.plan_end:g} s still to come."
    return [f"now {view.now:.1f} s.", ahead]


def _picture(frame: Frame) -> Reply:
    zoomed = f", zoom {frame.zoom:g}" if frame.camera == OUTSIDE_CAMERA else ""
    return [f"{frame.camera} camera at t={frame.time:.2f} s{zoomed}", Jpeg(frame.jpeg)]


def _spread(frames: list[Frame], limit: int) -> list[Frame]:
    """At most `limit` frames, evenly spread in order, always ending on the latest."""
    if len(frames) <= limit:
        return frames
    picks = np.linspace(0, len(frames) - 1, limit).round().astype(int)
    return [frames[i] for i in picks]
