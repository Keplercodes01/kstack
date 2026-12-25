"""Scenes: the world around the robot, loaded from a MuJoCo XML file.

kstack ships the scenes in WORLDS, each for testing something else. Without one, the
robot stands on an empty floor. A scene file is plain MJCF, in world coordinates (metres, x forward,
y left, z up; the robot stands at the origin and the floor is at z = 0):

    <mujoco model="primary">
      <worldbody>
        <geom name="table" type="box" size="0.25 0.30 0.02" pos="0.50 -0.60 0.88"/>
        <site name="target" pos="0.40 -0.38 0.90"/>
        <body name="cube" pos="0.40 -0.54 0.93">
          <freejoint/>
          <geom type="box" size="0.03 0.03 0.03" mass="0.1"/>
        </body>
      </worldbody>
    </mujoco>

Everything is worked out from the file:
- the scene's name is the model name (`<mujoco model="...">`), else the file name;
- every body with a free joint is an object, and its true pose goes into the
  rollout's objects.log;
- every site placed directly in the worldbody is a fixed reference point,
  saved in the rollout's meta.json.

The scene is chosen by whoever starts kstack, never by the agent. The
agent is told nothing about it and finds out through its camera and touch.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import mujoco

from . import DATA

# The scenes in scenes/, by file name, and what the console calls them.
WORLDS = {
    "plain": "Plain",  # a flat floor with marks: standing, turning, walking
    "grab": "Grab",  # objects on a table within reach: the hands, without a walk first
    "steps": "Steps",  # a step, stairs and a ramp: balance and placing the feet
    "primary": "Room",  # everything together
    "machine": "Machine",  # a chain reaction to repair and set off: precise placing, cause and effect
    "sushi": "Sushi",  # a counter that never stops turning: timing, a target that moves while the agent thinks
    "dojo": "Dojo",  # a bag, a wooden dummy and a speed ball: speed, force, and things that hit back
    "bridge": "Bridge",  # hanging planks and a swinging weight: balance on ground that moves; needs the full body
}
PREFIX = "scene/"  # scene names inside the model, so they never clash with the robot's


@dataclass(frozen=True)
class Scene:
    name: str
    build: Callable[[mujoco.MjSpec], None]
    # Free bodies whose true pose is logged for the researcher, never the agent.
    objects: tuple[str, ...] = ()
    # Fixed reference points saved with each rollout: name -> world x, y, z.
    markers: dict[str, list[float]] = field(default_factory=dict)

    @property
    def bodies(self) -> tuple[str, ...]:
        """The objects' body names inside the compiled model."""
        return tuple(PREFIX + name for name in self.objects)


EMPTY = Scene(name="empty", build=lambda spec: None)


def scene_file(name: str) -> Path:
    """The file of one of WORLDS, by its name, or any other scene file by its path."""
    return DATA / "scenes" / f"{name}.xml" if name in WORLDS else Path(name)


def load_scene(path: Path | str | None) -> Scene:
    """The scene in an MJCF file, or the empty floor if there is no file."""
    if path is None:
        return EMPTY
    path = Path(path).resolve()
    scene = mujoco.MjSpec.from_file(str(path))
    free = mujoco.mjtJoint.mjJNT_FREE
    objects = tuple(
        body.name for body in scene.bodies if any(joint.type == free for joint in body.joints)
    )
    markers = {
        site.name: [round(float(v), 6) for v in site.pos]
        for site in scene.worldbody.sites
        if site.name
    }

    def build(spec: mujoco.MjSpec) -> None:
        # A fresh copy each time the body is built: attaching uses up the spec.
        frame = spec.worldbody.add_frame()
        spec.attach(mujoco.MjSpec.from_file(str(path)), frame=frame, prefix=PREFIX)

    return Scene(name=scene.modelname or path.stem, build=build, objects=objects, markers=markers)
