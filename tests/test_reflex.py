"""Run with: .venv/bin/python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

from kstack import reflex
from kstack.body import load_body
from kstack.world import World

UPPER = load_body(full=False)
FULL = load_body(full=True)
SENSES = reflex.sense_names(UPPER)
SETTLE = 0.25  # long enough for a saved file to be noticed and take effect


class Parse(unittest.TestCase):
    def parse(self, text):
        return reflex.parse(text, SENSES, UPPER.channels)

    def test_a_rule_with_angles_and_motor_channels(self):
        (rule,) = self.parse(
            "# brace\n\nwhen gravity_torso_x above 0.3 right_elbow 20 right_elbow.stiffness 2  # comment\n"
        )
        self.assertEqual((rule.line, rule.sense, rule.above, rule.value), (3, "gravity_torso_x", True, 0.3))
        self.assertEqual(rule.targets, (("right_elbow", 20.0), ("right_elbow.stiffness", 2.0)))
        self.assertTrue(rule.holds(0.4))
        self.assertFalse(rule.holds(0.3))

    def test_refusals_name_the_line(self):
        for text, reason in [
            ("when nose above 1 right_elbow 20", "unknown sense 'nose'"),
            ("when right_elbow over 1 right_elbow 20", "'above' or 'below'"),
            ("when right_elbow above x right_elbow 20", "not a number"),
            ("when right_elbow above 1 right_knee 20", "unknown joint or channel 'right_knee'"),
            ("when right_elbow above 1 right_elbow 500", "outside its limits"),
            ("when right_elbow above 1 right_elbow 20 right_elbow 30", "appears twice"),
            ("@ 1.0 right_elbow 20", "expected 'when"),
            ("when right_elbow above 1", "expected 'when"),
        ]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(reflex.ReflexError, "line 1: .*" + reason):
                    self.parse(text)

    def test_pelvis_senses_only_on_the_full_body(self):
        self.assertNotIn("pelvis_height", SENSES)
        self.assertIn("pelvis_height", reflex.sense_names(FULL))
        self.assertIn("shear_right_palm", SENSES)


class Workspace(unittest.TestCase):
    body = UPPER

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.motion = root / "motion.traj"
        self.reflex = root / "reflex.traj"
        self.world = World(self.body, self.motion, reflex_file=self.reflex)
        self.shoulder = self.body.names.index("right_shoulder_pitch")

    def tearDown(self):
        self.dir.cleanup()

    def notes(self) -> list[str]:
        return [note.text for note in self.world.view(-1).notes]

    def fired(self) -> list[str]:
        return [note for note in self.notes() if "fired" in note]

    def planned(self, joint: int) -> float:
        return self.world.view(None).moments[-1].plan[joint]


class Firing(Workspace):
    def test_fires_once_on_gravity_and_holds_against_the_plan(self):
        self.reflex.write_text("when gravity_torso_x above 0.3 right_shoulder_pitch -40\n")
        self.motion.write_text("@ 1.0 waist_pitch 30\n@ 3.0 right_shoulder_pitch -10\n")
        self.world.advance(SETTLE)
        self.assertIn("reflex file in effect, 1 rule armed", self.notes())
        self.world.advance(3.0)
        self.assertEqual(len(self.fired()), 1)
        self.assertRegex(self.fired()[0], r"reflex line 1 fired: gravity_torso_x was 0\.3")
        self.assertAlmostEqual(self.planned(self.shoulder), -40.0)  # the plan's -10 is ignored
        self.world.advance(1.0)
        self.assertEqual(len(self.fired()), 1)  # still past the value, but it fires only once

        self.motion.write_text("@ 5.0 right_shoulder_pitch -10\n")  # a new plan takes the joint back
        self.world.advance(1.5)
        self.assertAlmostEqual(self.planned(self.shoulder), -10.0)

    def test_saving_again_rearms_and_a_refused_file_keeps_the_rules(self):
        rule = "when right_elbow above 20 right_shoulder_pitch -40\n"
        self.reflex.write_text(rule)
        self.motion.write_text("@ 0.5 right_elbow 30\n")
        self.world.advance(1.0)
        self.assertEqual(len(self.fired()), 1)

        self.reflex.write_text("when right_elbow above 20 right_knee 10\n")
        self.world.advance(SETTLE)
        self.assertTrue(any("reflex file refused" in note for note in self.notes()))
        self.assertEqual(len(self.fired()), 1)  # the old rule is spent, and stays so

        self.reflex.write_text(rule)  # the same rule, saved again
        self.world.advance(SETTLE)
        self.assertEqual(len(self.fired()), 2)

    def test_nothing_fires_without_a_reason(self):
        self.reflex.write_text("when touch_right_palm above 1 right_shoulder_pitch -40\n")
        self.world.advance(1.0)
        self.assertEqual(self.fired(), [])
        self.assertAlmostEqual(self.planned(self.shoulder), 0.0, places=0)


class FiringOnTheFullBody(Workspace):
    body = FULL

    def test_fires_on_feet_touch_and_pelvis_height(self):
        self.reflex.write_text(
            "when touch_left_heel above 1 left_shoulder_pitch -20\n"
            "when pelvis_height below 0.8 right_shoulder_pitch -40\n"
        )
        legs = " ".join(f"{n}.stiffness 0" for n in self.body.names if n.split("_", 1)[1].startswith(("hip", "knee")))
        self.motion.write_text(f"@ 0.5 {legs}\n")
        self.world.advance(3.0)
        fired = self.fired()
        self.assertEqual(len(fired), 2)
        self.assertIn("touch_left_heel", fired[0])
        self.assertIn("pelvis_height", fired[1])
        self.assertAlmostEqual(self.planned(self.shoulder), -40.0)


if __name__ == "__main__":
    unittest.main()
