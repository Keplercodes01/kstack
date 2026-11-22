"""Run with: .venv/bin/python -m unittest discover tests"""

import json
import tempfile
import unittest
from pathlib import Path

from kstack.body import load_body
from kstack.rollout import Rollout
from kstack.scenes import EMPTY as EMPTY_SCENE
from kstack.tools import Jpeg, Refused, Tools, fresh_workspace
from kstack.world import World

UPPER = load_body(full=False)
FULL = load_body(full=True)


def text_of(reply) -> str:
    return reply[0]


def rows(text: str) -> list[list[str]]:
    """Feedback lines, each as [time, kind, name, value, name, value, ...]."""
    return [line.split()[1:] for line in text.splitlines() if line.startswith("@ ")]


def names_in(text: str) -> set[str]:
    return {name for row in rows(text) for name in row[2::2]}


def frames_in(reply) -> list[str]:
    return [part for part in reply if isinstance(part, str) and part.startswith("head camera")]


class ToolsTest(unittest.TestCase):
    body = UPPER

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.workspace = root / "workspace"
        fresh_workspace(self.workspace)
        self.motion = self.workspace / "motion.traj"
        self.rollout = Rollout(root / "rollouts", EMPTY_SCENE, self.body)
        self.world = World(self.body, self.motion, rollout=self.rollout)
        self.tools = Tools(self.world, self.workspace, self.rollout, window=20)

    def tearDown(self):
        self.rollout.close()
        self.dir.cleanup()


class Instructions(ToolsTest):
    def test_the_rules_come_first_in_plain_english(self):
        text = self.tools.instructions()
        self.assertTrue(text.startswith("INSTRUCTIONS\nBe more instinctive. Don't overthink"))
        rules = text.index("THE RULES")
        self.assertLess(rules, 1500)  # within the first lines, before anything else
        for rule in (
            "The world never waits", "Saving the motion file is acting", "Start soon",
            "Edit, don't rewrite", "Cover your thinking", "Keep looking", "Change course at once",
            "safe to hold", "Measure your own delay", "Nothing checks your work",
            "You choose what you see", "where(angles) is forward kinematics",
        ):
            self.assertIn(rule, text)
        self.assertIn(str(self.motion), text)
        self.assertIn("Do not save memory notes", text)
        self.assertNotIn('"joint": ', text)  # no body tables here
        self.assertLess(len(text), 15000)
        self.assertNotIn("pelvis sensed", text)

    def test_the_body_is_its_own_reference(self):
        text = self.tools.body()
        for name in self.body.names:
            self.assertIn(f'"joint": "{name}"', text)
        self.assertTrue(text.startswith("BODY"))


class Look(ToolsTest):
    def test_look_now_shows_the_current_moment_and_one_frame(self):
        reply = self.tools.look()
        text = text_of(reply)
        self.assertTrue(text.startswith("now 0.0 s.\nNo rows still to come"))
        self.assertEqual([row[:2] for row in rows(text)], [["0.0", "plan"], ["0.0", "real"]])
        self.assertIn("touch_right_index", names_in(text))
        self.assertNotIn("right_index_PIP", names_in(text))  # fingers are left out
        self.assertIn("right_index_PIP", names_in(text_of(self.tools.look(fingers=True))))
        self.assertEqual(frames_in(reply), ["head camera at t=0.0 s"])
        self.assertNotIn("outside camera at t=0.0 s", reply)  # one camera at a time
        self.assertIsInstance(reply[2], Jpeg)
        self.assertEqual(self.world.time, 0.0)  # looking does not move anything

    def test_look_since_shows_everything_after_with_notes_in_place(self):
        self.motion.write_text("@ 2.0 right_elbow 40\n")
        self.world.advance(1.0)
        reply = self.tools.look(since=0.0)
        text = text_of(reply)
        self.assertTrue(text.startswith("now 1.0 s.\nThe motion file has rows up to 2 s still to come."))
        lines = text.splitlines()
        note = lines.index("# 0.2 motion file in effect, rows up to 2 s")
        self.assertEqual(lines[note - 1].split()[:3], ["@", "0.1", "real"])
        self.assertEqual(lines[2].split()[1:3], ["0.1", "plan"])
        self.assertIn("right_elbow", lines[note + 1])  # the elbow starts moving right after
        self.assertEqual(frames_in(reply), ["head camera at t=0.5 s", "head camera at t=1.0 s"])

    def test_a_long_span_carries_six_frames_ending_on_the_latest(self):
        self.world.advance(5.0)
        frames = frames_in(self.tools.look(since=0.0))
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[-1], "head camera at t=5.0 s")

    def test_the_agent_chooses_the_camera(self):
        self.world.advance(2.0)
        outside = self.tools.look(since=0.0, camera="outside")
        captions = [p for p in outside if isinstance(p, str) and "camera at" in p]
        self.assertEqual(captions, [f"outside camera at t={t} s" for t in ("0.5", "1.0", "1.5", "2.0")])
        head = self.tools.look(since=0.0)
        self.assertNotEqual(outside[2].data, head[2].data)
        with self.assertRaises(Refused):
            self.tools.look(camera="tail")

    def test_a_bad_since_is_refused(self):
        for since in ("soon", float("nan")):
            with self.assertRaises(Refused):
                self.tools.look(since=since)

    def test_the_workspace_keeps_the_recent_window_and_the_command_is_noted(self):
        self.world.advance(5.0)
        self.tools.look(since=4.0, command="wave")
        self.tools.look(command="wave")  # the same request again is not noted twice
        log = (self.workspace / "state.log").read_text()
        self.assertTrue(log.startswith("@ 3.1 plan waist_yaw "))  # the last 20 moments
        self.assertIn("right_index_PIP", log)  # every joint
        frames = sorted(path.name for path in (self.workspace / "frames").glob("*.jpg"))
        self.assertEqual(
            frames,
            [f"t{t}_{camera}.jpg" for t in ("0003.50", "0004.00", "0004.50", "0005.00") for camera in ("head", "outside")],
        )
        meta = json.loads((self.rollout.dir / "meta.json").read_text())
        self.assertEqual(meta["commands"], [{"sim_time": 5.0, "command": "wave"}])

    def test_a_fresh_workspace_has_no_old_motion_file(self):
        self.motion.write_text("@ 50 right_elbow 40\n")
        (self.workspace / "frames" / "t0001.00.jpg").write_bytes(b"old")
        fresh_workspace(self.workspace)
        self.assertFalse(self.motion.exists())
        self.assertEqual(list((self.workspace / "frames").iterdir()), [])


def parts(reply) -> dict[str, list[float]]:
    """where's lines as name -> the first three numbers (the position)."""
    out = {}
    for line in reply[0].splitlines()[1:]:
        name, *rest = line.split()
        out[name] = [float(v) for v in rest[:3]]
    return out


class Where(ToolsTest):
    def test_it_is_forward_kinematics_from_the_pelvis(self):
        at_rest = parts(self.tools.where())
        self.assertEqual(at_rest["head_camera"], [0.1, 0.0, 0.678])
        self.assertEqual(at_rest["right_hand_C_MC"], [0.311, -0.183, 0.214])
        self.assertIn("looks 1.000 0.000 0.000", self.tools.where()[0])
        self.assertNotIn("right_ankle_pitch_link", at_rest)  # the upper body has no feet to move

        raised = parts(self.tools.where({"right_shoulder_pitch": -90, "right_elbow": 0}))
        self.assertGreater(raised["right_index_fingertip"][2], at_rest["right_index_fingertip"][2] + 0.2)
        self.assertEqual(raised["left_index_fingertip"], at_rest["left_index_fingertip"])
        self.assertEqual(self.world.time, 0.0)  # nothing moved
        self.assertEqual(parts(self.tools.where()), at_rest)

    def test_left_out_joints_are_where_they_were_measured(self):
        self.motion.write_text("@ 1.0 right_elbow 60\n")
        self.world.advance(2.0)
        now = parts(self.tools.where())
        self.assertNotEqual(now["right_hand_C_MC"], [0.311, -0.183, 0.214])
        commanded = parts(self.tools.where({"right_elbow": 60}))  # the elbow measured just short of 60
        for a, b in zip(commanded["right_hand_C_MC"], now["right_hand_C_MC"]):
            self.assertAlmostEqual(a, b, delta=0.01)

    def test_bad_angles_are_refused(self):
        for angles, reason in (({"right_knuckle": 10}, "unknown joint"), ({"right_elbow": 500}, "outside its limits")):
            with self.assertRaises(Refused) as caught:
                self.tools.where(angles)
            self.assertIn(reason, str(caught.exception))

    def test_the_guide_says_where_is_forward_kinematics(self):
        text = self.tools.instructions()
        self.assertIn("where(angles) is forward kinematics", text)
        self.assertIn("WHERE (forward kinematics)", text)


class FullBody(ToolsTest):
    body = FULL

    def test_the_pelvis_is_on_the_real_line(self):
        text = text_of(self.tools.look())
        self.assertIn("pelvis_height", rows(text)[1])
        self.assertNotIn("pelvis_height", rows(text)[0])
        self.assertIn("pelvis sensed", self.tools.instructions())
        self.assertIn("gravity_pelvis_z", rows(text)[1])
        self.assertIn("touch_back", rows(text)[1])
        self.assertIn("which way gravity pulls", self.tools.instructions())
        self.assertIn("if you move carelessly it falls over", self.tools.instructions())

    def test_where_includes_the_feet(self):
        self.assertEqual(parts(self.tools.where())["left_ankle_pitch_link"], [0.021, 0.079, -0.985])


if __name__ == "__main__":
    unittest.main()
