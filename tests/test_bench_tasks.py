"""Run with: .venv/bin/python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

import mujoco

from kbench.tasks import SCENE, TASKS, fallen
from kstack.body import load_body
from kstack.scenes import PREFIX, load_scene
from kstack.world import World

PRIMARY = load_scene(SCENE)
BODY = load_body(PRIMARY.build, full=True)


class Checks(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.motion = Path(self.folder.name) / "motion.traj"
        self.world = World(BODY, self.motion, PRIMARY.bodies)

    def tearDown(self):
        self.folder.cleanup()

    def place(self, name: str, x: float, y: float, z: float) -> None:
        """Put a free object somewhere by hand, still."""
        model, data = self.world.model, self.world.data
        joint = model.body(PREFIX + name).jntadr[0]
        data.qpos[model.jnt_qposadr[joint] : model.jnt_qposadr[joint] + 3] = (x, y, z)
        data.qvel[model.jnt_dofadr[joint] : model.jnt_dofadr[joint] + 6] = 0
        mujoco.mj_forward(model, data)

    def test_doing_nothing_does_no_task_and_does_not_fall(self):
        self.world.advance(2.0)
        for task in TASKS.values():
            self.assertFalse(task.check(self.world), task.name)
        self.assertFalse(fallen(self.world))

    def test_the_cube_counts_once_it_rests_on_the_square(self):
        self.place("cube", 1.88, 0.15, 0.93)
        self.world.advance(0.5)
        self.assertTrue(TASKS["push_cube"].check(self.world))

    def test_the_cube_counts_near_the_edge_of_the_square(self):
        self.place("cube", 1.88 + 0.04, 0.15 - 0.04, 0.93)
        self.world.advance(0.5)
        self.assertTrue(TASKS["push_cube"].check(self.world))

    def test_the_cube_beside_the_square_does_not_count(self):
        self.place("cube", 1.88, 0.15 + 0.06, 0.93)
        self.world.advance(0.5)
        self.assertFalse(TASKS["push_cube"].check(self.world))

    def test_the_cube_held_above_the_square_does_not_count(self):
        self.place("cube", 1.88, 0.15, 1.10)
        self.assertFalse(TASKS["push_cube"].check(self.world))

    def test_a_fall_is_seen(self):
        self.motion.write_text("@ 0.7 left_hip_pitch -80 right_hip_pitch -80\n")
        self.world.advance(3.0)
        self.assertTrue(fallen(self.world))


if __name__ == "__main__":
    unittest.main()
