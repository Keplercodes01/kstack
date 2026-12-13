"""The tasks: what the agent is told, how long it has, and how it is judged.

Every task happens in kstack's primary world (scenes/primary.xml). The agent
is told the sentence and nothing else. The check reads the sim's true state,
which the agent never sees.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from kstack import DATA
from kstack.body import FOOT
from kstack.scenes import PREFIX
from kstack.world import World

SCENE = DATA / "scenes" / "primary.xml"
RESTING = 0.01  # metres an object may be off the height it started at and still rest on its surface


@dataclass(frozen=True)
class Task:
    name: str
    sentence: str  # what the agent is told, word for word
    limit: float  # sim seconds the trial may last
    check: Callable[[World], bool]  # does the world, as it is now, show the task done?


def cube_on_target(world: World) -> bool:
    """The red cube rests on the green square: its centre over the square, at table height."""
    cube = world.model.body(PREFIX + "cube")
    centre = world.data.xpos[cube.id]
    square = world.model.geom(PREFIX + "target_paint")
    over = np.all(np.abs(centre[:2] - square.pos[:2]) <= square.size[:2])
    on_table = abs(centre[2] - cube.pos[2]) < RESTING  # it starts out resting on the table
    return bool(over and on_table)


def fallen(world: World) -> bool:
    """Some part of the robot other than its feet touches the floor."""
    model, data = world.model, world.data
    floor = model.geom("floor").id
    feet = {model.body(f"{side}_{FOOT}").id for side in ("left", "right")}
    for contact in data.contact[: data.ncon]:
        if floor not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == floor else contact.geom1
        body = model.geom_bodyid[other]
        if body not in feet and not model.body(body).name.startswith(PREFIX):
            return True
    return False


TASKS = {
    task.name: task
    for task in (
        Task("push_cube", "Push the red cube onto the green square.", 300.0, cube_on_target),
    )
}
