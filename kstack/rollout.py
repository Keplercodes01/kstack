"""The rollout: one folder per run of the world, written as it happens.

A run lasts from starting `serve` to stopping it. It can hold many user
commands; meta.json lists each with the sim time at which the agent began on it.

    rollouts/2026-11-18_15-04-05_primary/
        meta.json    commands, scene, fixed reference points
        state.log    every 0.1 s: plan and real angles of every joint, pelvis and touch
        motion.log   every version of the motion file the agent saved, what became of it, and what it said
        objects.log  true object poses every 0.1 s, never shown to the agent
        frames/      every frame from both cameras, one each every 0.25 s

The console's are light: no frames, the logs zipped (state.log.gz and so on, which zcat
reads), and the page's chat beside them in chat.jsonl, without its pictures.

Nothing is ever deleted: clearing out old rollouts is up to whoever keeps them.
"""

import gzip
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .body import Body
from .scenes import Scene
from .world import Frame, Moment, format_moments, format_objects

META = "meta.json"
FLUSH_SECONDS = 1.0  # how often the logs are pushed to disk


class Rollout:
    def __init__(self, root: Path, scene: Scene, body: Body, light: bool = False):
        self.scene = scene
        self.body = body
        self.started = datetime.now()
        self.commands: list[dict] = []
        self.dir = _new_folder(Path(root), f"{self.started:%Y-%m-%d_%H-%M-%S}_{scene.name}")
        self._light = light
        if not light:
            (self.dir / "frames").mkdir()
        self._state = self._open("state.log")
        self._motion = self._open("motion.log")
        self._objects = self._open("objects.log") if scene.objects else None
        self._objects_begun = False
        self._last: Moment | None = None  # so the state log carries on listing only changes
        self._flushed = 0.0
        self._write_meta()

    def _open(self, name: str):
        return gzip.open(self.dir / f"{name}.gz", "at") if self._light else (self.dir / name).open("a")

    def chat(self, events: list[dict]) -> None:
        """What was asked, thought, said and done, as the console's page shows it."""
        with (self.dir / "chat.jsonl").open("a") as log:
            for event in events:
                log.write(json.dumps({key: value for key, value in event.items() if key != "images"}) + "\n")
        asked = [event for event in events if event["type"] == "prompt"]
        if asked:
            self.commands += [
                {"sim_time": event["t"], "command": event["text"], "model": event["model"], "effort": event["effort"]} for event in asked
            ]
            self._write_meta()

    def note_command(self, command: str, sim_time: float) -> None:
        """Record a user command, unless it is the one already being worked on."""
        if command and (not self.commands or self.commands[-1]["command"] != command):
            self.commands.append({"sim_time": round(sim_time, 3), "command": command})
            self._write_meta()

    def moment(self, moment: Moment) -> None:
        text = format_moments(self.body.names, [moment], self.body.touch_names, previous=self._last)
        if text:
            self._state.write(text + "\n")
        self._last = moment
        if moment.time - self._flushed >= FLUSH_SECONDS:
            self.flush()
            self._flushed = moment.time

    def frame(self, frame: Frame) -> None:
        if self._light:
            return
        (self.dir / "frames" / frame_name(frame.time, frame.camera)).write_bytes(frame.jpeg)

    def objects(self, sim_time: float, poses: np.ndarray) -> None:
        first, self._objects_begun = not self._objects_begun, True
        self._objects.write(format_objects(self.scene.objects, [(sim_time, poses)], header=first) + "\n")

    def motion(self, sim_time: float, text: str, note: str) -> None:
        self._motion.write(f"### {sim_time:.1f} s: {note}\n{text.rstrip()}\n\n")

    def note(self, sim_time: float, note: str) -> None:
        self._motion.write(f"### {sim_time:.1f} s: {note}\n\n")

    def flush(self) -> None:
        for log in (self._state, self._motion, self._objects):
            if log:
                log.flush()

    def close(self) -> None:
        for log in (self._state, self._motion, self._objects):
            if log:
                log.close()

    def _write_meta(self) -> None:
        meta = {
            "scene": self.scene.name,
            "robot": self.body.robot.label,
            "hands": self.body.hand.label,
            "body": "full" if self.body.full else "upper",
            "joints": len(self.body.joints),
            "markers": self.scene.markers,
            "started": self.started.isoformat(timespec="seconds"),
            "commands": self.commands,
        }
        (self.dir / META).write_text(json.dumps(meta, indent=2) + "\n")


def frame_name(sim_time: float, camera: str) -> str:
    return f"t{sim_time:07.2f}_{camera}.jpg"  # zero-padded, so names sort by time


def _new_folder(root: Path, stem: str) -> Path:
    path, suffix = root / stem, 2
    while path.exists():
        path, suffix = root / f"{stem}_{suffix}", suffix + 1
    path.mkdir(parents=True)
    return path
