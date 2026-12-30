"""The world: one simulation that never stops.

The sim follows the wall clock at 1x, whatever the agent is doing. Every 0.1 s
it checks the motion file; once a saved change has settled, it runs the safety
check and, if the file passes, makes it the plan from that moment on. If it
fails, the old plan keeps playing. Either way a note says so. Words in the
file are said aloud when their row's time comes, and a note says so too.

Every 0.1 s it records what the body sensed next to what the motors were aiming
for, and every 0.25 s a frame from each camera, the head and the outside one, which the
agent may zoom. Only the last minute stays in memory, for the next glimpse; everything goes to the rollout as it happens.

The sim runs on one thread (the main one, which owns the viewer and the
renderer). `view` may be called from any other.
"""

import io
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from . import motion
from .body import (
    BASE_NAMES,
    CAMERA_HEIGHT,
    CAMERA_NAME,
    CAMERA_WIDTH,
    CAMERAS,
    GRAVITY_NAMES,
    OUTSIDE_CAMERA,
    Body,
    outside_fovy,
)

LOG_PERIOD = 0.1  # seconds between recorded moments, and between looks at the motion file
FRAME_PERIOD = 0.25  # seconds between frames from each camera
KEEP_SECONDS = 60  # how much stays in memory: enough to cover the longest turn between two glimpses
MAX_CATCH_UP_SECONDS = 0.1  # if the sim falls further behind the wall clock, it lets go
JPEG_QUALITY = 75
REFUSED = "motion file refused, the previous plan keeps playing"


@dataclass(frozen=True)
class Moment:
    """One recorded moment. Angles in degrees, in joint order."""

    time: float
    plan: np.ndarray  # the angle each motor was aiming for
    real: np.ndarray  # the angle each joint was measured at
    base: np.ndarray | None  # free-standing body only: pelvis roll, pitch, yaw (deg) and height (m)
    touch: np.ndarray  # contact force on each touch patch, newtons
    gravity: np.ndarray | None = None  # which way gravity pulls in each of GRAVITY_PARTS' links


@dataclass(frozen=True)
class Frame:
    time: float
    jpeg: bytes
    camera: str = CAMERA_NAME  # "head", or "outside" for the third-person view
    zoom: float = 1.0  # the outside camera's zoom when it was taken


@dataclass(frozen=True)
class Note:
    """What became of a saved motion file, or words the robot said."""

    time: float
    text: str


@dataclass(frozen=True)
class View:
    """What happened after some time, as `watch` and `glimpse` hand it over."""

    now: float
    moments: list[Moment]
    frames: list[Frame]
    notes: list[Note]
    plan_end: float | None  # time of the last row still to come, if any


class World:
    def __init__(self, body: Body, motion_file: Path, objects: tuple[str, ...] = (), rollout=None, voice=None, keep: float = KEEP_SECONDS):
        self.body = body
        self.model = body.model
        self.data = mujoco.MjData(self.model)
        self.motion_file = Path(motion_file)
        self.objects = objects  # free scene bodies whose true pose goes to the rollout only
        self._object_ids = [self.model.body(name).id for name in objects]
        self.rollout = rollout
        self.rollout_error: str | None = None  # why the rollout ended by itself, if it did
        self.voice = voice  # says the file's words aloud; without one they are only noted
        self.viewer = None  # set to a passive viewer to watch and pull objects
        self.lock = threading.Lock()  # guards what `view` reads

        dt = self.model.opt.timestep
        self._steps_per_log = round(LOG_PERIOD / dt)
        self._steps_per_frame = round(FRAME_PERIOD / dt)
        self.moments: deque[Moment] = deque(maxlen=round(keep / LOG_PERIOD))
        self.frames: deque[Frame] = deque(maxlen=round(keep / FRAME_PERIOD) * len(CAMERAS))
        self.notes: deque[Note] = deque(maxlen=round(keep / LOG_PERIOD))
        self._renderer = None
        self.outside_zoom = 1.0  # set by the agent's watch; applies from the next frame
        self._outside_id = self.model.camera(OUTSIDE_CAMERA).id
        self._frame_zoom = 1.0  # the zoom the outside camera's frames are taken at
        self._channel_names = [c.name for c in body.channels]
        self._limits = motion.bounds(body.channels)

        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        # hold the starting pose with the default motor settings until a file says otherwise
        self.commanded = body.default_command(body.measured(self.data))
        body.command(self.data, self.commanded)
        self._paths: motion.Paths | None = None
        self._plan_end: float | None = None
        self._starts: motion.Starts = []  # the times given to the bare '@'s of the file in effect
        self._speech: list[tuple[float, str]] = []  # words still to say, from the file in effect, in time order
        self._stamp = None  # (mtime, size) of the motion file at the last check
        self._settled = True
        self._text: str | None = ""  # the last file text that was checked; None if it could not be read
        self._wall_origin: float | None = None  # wall-clock time at sim time 0
        self._record_moment()
        self._record_frame()

    @property
    def time(self) -> float:
        return round(self.steps * self.model.opt.timestep, 6)

    def keep_up(self, now: float | None = None) -> None:
        """Advance the sim to where the wall clock says it should be. Call it continuously."""
        now = time.perf_counter() if now is None else now
        dt = self.model.opt.timestep
        if self._wall_origin is None:
            self._wall_origin = now - self.steps * dt
        due = int((now - self._wall_origin) / dt + 1e-6) - self.steps
        limit = round(MAX_CATCH_UP_SECONDS / dt)
        if due > limit:  # too far behind to catch up: let the sim clock slip
            self._wall_origin += (due - limit) * dt
            due = limit
        if due > 0 and self.viewer:
            self._apply_mouse_forces()
        for _ in range(due):
            self.step()

    def advance(self, seconds: float) -> None:
        """Run `seconds` of sim time at once, ignoring the wall clock: for tests and `play`."""
        for _ in range(round(seconds / self.model.opt.timestep)):
            self.step()

    def step(self) -> None:
        """One physics timestep along the plan."""
        if self._paths is not None:
            self.commanded = motion.sample(self._paths, (self.steps + 1) * self.model.opt.timestep, self._limits)
        self.body.command(self.data, self.commanded)
        mujoco.mj_step(self.model, self.data)
        self.steps += 1
        while self._speech and self._speech[0][0] <= self.time + 1e-9:
            self._say(self._speech.pop(0)[1])
        if self.steps % self._steps_per_log == 0:
            self._check_file()
            self._record_moment()
        if self.steps % self._steps_per_frame == 0:
            self._record_frame()

    def view(self, since: float | None) -> View:
        """Everything recorded after `since`, or only the latest moment and frames if None.
        There is always at least the latest frame from each camera, even when none
        was taken after `since`."""
        with self.lock:
            now = self.time
            latest = [next(f for f in reversed(self.frames) if f.camera == c) for c in CAMERAS]
            if since is None:
                moments, frames, notes = [self.moments[-1]], latest, []
            else:
                after = since + 1e-6
                moments = [m for m in self.moments if m.time > after]
                frames = [f for f in self.frames if f.time > after]
                frames += [f for f in latest if not any(g.camera == f.camera for g in frames)]
                notes = [n for n in self.notes if n.time > after]
            end = self._plan_end if self._plan_end is not None and self._plan_end > now else None
            return View(now, moments, frames, notes, end)

    def has_checked(self, saved: tuple[int, int] | None) -> bool:
        """Whether this save of the motion file (its time and size) has been taken or refused yet."""
        return self._settled and self._stamp == saved

    def file_note(self) -> Note | None:
        """What became of the last motion file that was saved."""
        with self.lock:
            return next((note for note in reversed(self.notes) if note.text.startswith("motion file")), None)

    def zoom_outside(self, zoom: float) -> None:
        """Zoom the outside camera from its next frame on, until changed again."""
        self.outside_zoom = zoom

    def _check_file(self) -> None:
        """Take a saved motion file into effect once it has stopped changing."""
        try:
            stat = self.motion_file.stat()
            stamp = (stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            stamp = None
        if stamp != self._stamp:  # still being written, perhaps: look again next time
            self._stamp, self._settled = stamp, False
            return
        if self._settled:
            return
        self._settled = True
        try:
            text = self.motion_file.read_text("utf-8")
        except FileNotFoundError:
            text = ""
        except (OSError, UnicodeDecodeError) as error:
            self._text = None  # whatever is saved next is taken, the same as before included
            self._note_file("", f"{REFUSED}: it cannot be read as UTF-8 text ({error})")
            return
        if text == self._text:
            return
        self._text = text
        self._take(text)

    def _take(self, text: str) -> None:
        now = self.time
        try:
            rows = motion.parse(text, self._channel_names, now, self._starts)
            paths = motion.plan(rows, self.body.channels, now, self.commanded)
        except motion.MotionError as error:
            note = f"{REFUSED}: {error}"
        else:
            self._paths = paths
            self._speech = [(row.time, row.speech) for row in rows if row.speech and row.time > now]
            ahead = [row.time for row in rows if row.time > now and row.opening is None]
            self._plan_end = ahead[-1] if ahead else None
            starts = motion.starts(rows)
            filled = [f"{when:g} s" for opening, when in starts if (opening, when) not in self._starts]
            self._starts = starts
            note = (
                "motion file in effect, "
                + (f"@ is {' and '.join(filled)}, " if filled else "")
                + (f"rows up to {ahead[-1]:g} s" if ahead else "no rows ahead: holding the current targets")
            )
        self._note_file(text, note)

    def _note_file(self, text: str, note: str) -> None:
        """Say what became of a saved motion file."""
        with self.lock:
            self.notes.append(Note(self.time, note))
        self._log("motion", self.time, text, note)

    def record(self, rollout) -> None:
        """Write the world to `rollout` from now on, starting with the motion file in effect."""
        self.rollout, self.rollout_error = rollout, None
        note = self.file_note()
        if note:
            self._log("motion", note.time, self._text or "", note.text)

    def _log(self, what: str, *args) -> None:
        """Write to the rollout, if there is one. If that fails, as on a full disk, the
        rollout ends there and the world goes on."""
        if self.rollout:
            try:
                getattr(self.rollout, what)(*args)
            except OSError as error:
                self.rollout, self.rollout_error = None, str(error)
                print(f"the rollout ended: {error}", flush=True)

    def _say(self, words: str) -> None:
        if self.voice:
            self.voice(words)
        note = Note(self.time, f'said "{words}"')
        with self.lock:
            self.notes.append(note)
        self._log("note", note.time, note.text)

    def _record_moment(self) -> None:
        n = len(self.body.joints)
        moment = Moment(
            self.time,
            self.commanded[:n].copy(),
            self.body.measured(self.data),
            self.body.base(self.data),
            self.body.touch(self.data),
            self.body.gravity(self.data),
        )
        with self.lock:
            self.moments.append(moment)
        self._log("moment", moment)
        if self.rollout and self.objects:
            self._log("objects", moment.time, self.object_poses())

    def _record_frame(self) -> None:
        zoom = self.outside_zoom
        if zoom != self._frame_zoom:
            self._frame_zoom = zoom
            self.model.cam_fovy[self._outside_id] = outside_fovy(zoom)
            self._log("note", self.time, f"outside camera zoom {zoom:g}")
        frames = [Frame(self.time, self.render(camera), camera, zoom if camera == OUTSIDE_CAMERA else 1.0) for camera in CAMERAS]
        with self.lock:
            self.frames.extend(frames)
        for frame in frames:
            self._log("frame", frame)

    def render(self, camera: str = CAMERA_NAME) -> bytes:
        """What a camera sees right now, as a JPEG."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, CAMERA_HEIGHT, CAMERA_WIDTH)
        self._renderer.update_scene(self.data, camera)
        buffer = io.BytesIO()
        Image.fromarray(self._renderer.render()).save(buffer, format="JPEG", quality=JPEG_QUALITY)
        return buffer.getvalue()

    def object_poses(self) -> np.ndarray:
        """True position and orientation of every scene object, flattened."""
        poses = [np.concatenate([self.data.xpos[i], self.data.xquat[i]]) for i in self._object_ids]
        return np.concatenate(poses) if poses else np.zeros(0)

    def _apply_mouse_forces(self) -> None:
        """Turn the user's mouse drag in the viewer into a force on the grabbed body."""
        with self.viewer.lock():
            self.data.xfrc_applied[:] = 0
            mujoco.mjv_applyPerturbPose(self.model, self.data, self.viewer.perturb, 0)
            mujoco.mjv_applyPerturbForce(self.model, self.data, self.viewer.perturb)


def _number(value: float, digits: int = 1) -> str:
    return f"{round(float(value), digits) + 0.0:.{digits}f}"  # "+ 0.0" turns -0.0 into 0.0


def format_moments(
    names: list[str],
    moments: list[Moment],
    touch_names: list[str] = (),
    joints: list[int] | None = None,
    previous: Moment | None = None,
) -> str:
    """Moments in the motion file's own form, two lines each:

        @ 2.1 plan right_elbow 30.0
        @ 2.1 real right_elbow 29.6 touch_right_index_tip 1.2 shear_right_index_tip 0.4

    `plan` is the angle each motor was aiming for, `real` where the joint was.
    A joint is listed on both lines when either value changed since the moment
    before, as printed, so the two always line up. The pelvis, gravity and touch
    appear only on `real` and only when they changed. With no `previous`, the first
    moment lists everything. `joints` picks which joints to show (all if None).
    """
    pick = list(range(len(names))) if joints is None else joints
    shown = [names[i] for i in pick]

    def read(moment: Moment) -> tuple[dict, dict, dict]:
        plan = {name: _number(v) for name, v in zip(shown, moment.plan[pick])}
        real = {name: _number(v) for name, v in zip(shown, moment.real[pick])}
        senses = {}
        if moment.base is not None:
            *tilt, height = moment.base
            senses |= {name: _number(v) for name, v in zip(BASE_NAMES, tilt)}
            senses[BASE_NAMES[-1]] = _number(height, 2)
        if moment.gravity is not None:
            senses |= {name: _number(v, 2) for name, v in zip(GRAVITY_NAMES, moment.gravity)}
        senses |= {name: _number(v) for name, v in zip(touch_names, moment.touch)}
        return plan, real, senses

    lines = []
    before = read(previous) if previous is not None else ({}, {}, {})
    for moment in moments:
        plan, real, senses = read(moment)
        moved = [n for n in shown if plan[n] != before[0].get(n) or real[n] != before[1].get(n)]
        felt = [n for n in senses if senses[n] != before[2].get(n)]
        stamp = f"@ {moment.time:.1f}"
        if moved:
            lines.append(f"{stamp} plan " + " ".join(f"{n} {plan[n]}" for n in moved))
        if moved or felt:
            values = [f"{n} {real[n]}" for n in moved] + [f"{n} {senses[n]}" for n in felt]
            lines.append(f"{stamp} real " + " ".join(values))
        before = (plan, real, senses)
    return "\n".join(lines)


def format_objects(names: tuple[str, ...], rows: list[tuple[float, np.ndarray]], header: bool = True) -> str:
    """True object poses as text: time, then x y z qw qx qy qz per object."""
    lines = []
    if header:
        fields = [f"{name}_{axis}" for name in names for axis in ("x", "y", "z", "qw", "qx", "qy", "qz")]
        lines.append("t " + " ".join(fields))
    for when, poses in rows:
        lines.append(f"{when:.1f} " + " ".join(f"{value:.4f}" for value in poses))
    return "\n".join(lines)
