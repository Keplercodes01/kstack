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
        self.tools = Tools(self.world, self.workspace, self.rollout)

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
            "1. Be extremely fast. Don't sit idle.", "Internalise properly, this is the most important rule.", "2. Balance is paramount", "The world never waits", "Saving the motion file is acting", "5. Start soon. Start every new motion with a new @",
            "Edit, don't rewrite", "Keep looking", "Change course at once",
            "safe to hold", "10. Nothing checks your work",
            "You choose what you see", "12. Never give up", "13. Move from the instant you receive the message",
            "14. Stay around",
        ):
            self.assertIn(rule, text)
        self.assertNotIn("Cover your thinking", text)
        self.assertNotIn("where(", text)
        self.assertNotIn("delay", text)  # the clock gives the time; nothing to work out
        self.assertIn(str(self.motion), text)
        self.assertIn("The file does not exist until you first write it.", text)
        self.assertIn("Do not save memory notes", text)
        self.assertNotIn('"joint": ', text)  # no body tables here
        self.assertLess(len(text), 15000)
        self.assertNotIn("pelvis sensed", text)
        self.assertNotIn("balanced stance", text)
        self.assertIn("3. Plan the whole task", text)
        self.assertIn("2. Move right away, before you read or plan anything more: make a small first move", text)

    def test_the_body_is_its_own_reference(self):
        text = self.tools.body()
        for name in self.body.names:
            self.assertIn(f'"joint": "{name}"', text)
        self.assertTrue(text.startswith("BODY"))


class Clock(ToolsTest):
    def test_the_clock_tells_the_time_and_nothing_else(self):
        self.assertEqual(self.tools.clock(), "now 0.0 s.")
        self.world.advance(1.3)
        self.assertEqual(self.tools.clock(), "now 1.3 s.")


class Look(ToolsTest):
    def test_look_now_shows_the_current_moment_and_one_frame(self):
        reply = self.tools.look()
        text = text_of(reply)
        self.assertTrue(text.startswith("now 0.0 s.\nNo rows still to come"))
        self.assertEqual([row[:2] for row in rows(text)], [["0.0", "plan"], ["0.0", "real"]])
        self.assertIn("touch_right_index_tip", names_in(text))
        self.assertIn("shear_right_index_tip", names_in(text))
        self.assertNotIn("right_index_PIP", names_in(text))  # fingers are left out
        self.assertIn("right_index_PIP", names_in(text_of(self.tools.look(fingers=True))))
        self.assertEqual(frames_in(reply), ["head camera at t=0.00 s"])
        self.assertNotIn("outside camera at t=0.00 s", reply)  # one camera at a time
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
        self.assertEqual(frames_in(reply), [f"head camera at t={t} s" for t in ("0.25", "0.50", "0.75", "1.00")])

    def test_a_long_span_carries_six_frames_ending_on_the_latest(self):
        self.world.advance(5.0)
        frames = frames_in(self.tools.look(since=0.0))
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[-1], "head camera at t=5.00 s")

    def test_the_agent_chooses_the_camera(self):
        self.world.advance(2.0)
        outside = self.tools.look(since=0.0, camera="outside")
        captions = [p for p in outside if isinstance(p, str) and "camera at" in p]
        self.assertEqual(captions, [f"outside camera at t={t} s, zoom 1" for t in ("0.25", "0.50", "1.00", "1.25", "1.75", "2.00")])
        head = self.tools.look(since=0.0)
        self.assertNotEqual(outside[2].data, head[2].data)
        with self.assertRaises(Refused):
            self.tools.look(camera="tail")

    def test_the_outside_camera_zooms_until_changed(self):
        self.world.advance(0.5)
        wide = self.tools.look(camera="outside", zoom=2.5)
        self.assertEqual(wide[1], "outside camera at t=0.50 s, zoom 1")  # a new zoom shows from the next frame
        self.world.advance(0.5)
        reply = self.tools.look(since=0.5, camera="outside")
        captions = [p for p in reply if isinstance(p, str) and "camera at" in p]
        self.assertEqual(captions, ["outside camera at t=0.75 s, zoom 2.5", "outside camera at t=1.00 s, zoom 2.5"])
        self.assertNotEqual(reply[-1].data, wide[2].data)
        self.tools.look(camera="outside", zoom=1)
        self.world.advance(0.25)
        self.assertEqual(self.tools.look(camera="outside")[1], "outside camera at t=1.25 s, zoom 1")
        self.rollout.flush()
        self.assertIn("outside camera zoom 2.5", (self.rollout.dir / "motion.log").read_text())

    def test_zoom_is_refused_for_the_eyes_and_outside_its_range(self):
        for camera, zoom in (("head", 2), ("outside", 0.5), ("outside", 3.5), ("outside", float("nan")), ("outside", "near")):
            with self.assertRaises(Refused):
                self.tools.look(camera=camera, zoom=zoom)
        self.assertEqual(self.world.outside_zoom, 1.0)

    def test_a_bad_since_is_refused(self):
        for since in ("soon", float("nan")):
            with self.assertRaises(Refused):
                self.tools.look(since=since)

    def test_the_command_is_noted_and_no_feedback_is_kept_on_disk(self):
        self.world.advance(5.0)
        self.tools.look(since=4.0, command="wave")
        self.tools.look(command="wave")  # the same request again is not noted twice
        self.assertEqual(list(self.workspace.iterdir()), [])
        meta = json.loads((self.rollout.dir / "meta.json").read_text())
        self.assertEqual(meta["commands"], [{"sim_time": 5.0, "command": "wave"}])

    def test_a_fresh_workspace_has_no_old_motion_file(self):
        self.motion.write_text("@ 50 right_elbow 40\n")
        fresh_workspace(self.workspace)
        self.assertFalse(self.motion.exists())


class WatchMode(ToolsTest):
    def setUp(self):
        super().setUp()
        self.tools.live = True

    def test_only_where_glimpses_can_be_sent(self):
        self.assertIn("get into watch mode: call watch()", self.tools.instructions())
        self.tools.live = False
        self.assertNotIn("watch(", self.tools.instructions())
        with self.assertRaises(Refused):
            self.tools.watch()

    def test_glimpses_cover_the_watch_only_and_carry_on_from_each_other(self):
        self.world.advance(3.0)
        self.assertIsNone(self.tools.glimpse())  # not watching
        self.tools.watch(camera="outside")
        self.assertIsNone(self.tools.glimpse())  # nothing new yet
        self.world.advance(1.0)
        text, caption, picture = self.tools.glimpse()
        self.assertTrue(text.startswith("now 4.0 s."))
        self.assertEqual(float(rows(text)[0][0]), 3.1)  # nothing from before the watch
        self.assertIn("right_elbow", names_in(text))  # the first lists everything
        self.assertEqual(caption, "outside camera at t=4.00 s, zoom 1")
        self.assertIsInstance(picture, Jpeg)
        self.world.advance(1.0)
        later = self.tools.glimpse()[0]
        self.assertGreater(min([float(row[0]) for row in rows(later)], default=5.0), 4.0)
        self.assertLess(len(later), len(text))  # only what changed

    def test_saving_ends_the_watch(self):
        self.tools.watch()
        self.motion.write_text("@\n+0.5 right_elbow 40\n")
        self.world.advance(1.0)
        self.assertIsNone(self.tools.glimpse())
        self.assertIsNone(self.tools.watching)

    def test_a_save_just_before_the_watch_is_told_in_it(self):
        self.motion.write_text("@\n+0.5 right_elbow 40\n")
        self.tools.watch()  # before the world has taken the file
        self.world.advance(1.0)
        self.assertIn("motion file in effect", self.tools.glimpse()[0])
        self.assertIn("motion file in effect", self.tools.watch())  # and when it was taken before the call

    def test_the_agent_can_stop_watching(self):
        self.tools.watch()
        self.tools.watch(on=False)
        self.world.advance(1.0)
        self.assertIsNone(self.tools.glimpse())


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
        self.assertIn("3. Before anything else, get into a balanced stance", self.tools.instructions())
        self.assertIn("4. Plan the whole task", self.tools.instructions())
        self.assertIn("start bending into the balanced stance of step 3", self.tools.instructions())


if __name__ == "__main__":
    unittest.main()
