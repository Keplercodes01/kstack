"""Run with: .venv/bin/python -m unittest discover tests"""

import gzip
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from kstack.body import load_body
from kstack.rollout import Rollout
from kstack.scenes import EMPTY as EMPTY_SCENE
from kstack.scenes import load_scene
from kstack.world import Moment, World, format_moments

UPPER = load_body(full=False)
FULL = load_body(full=True)
PRIMARY_SCENE = load_scene(Path(__file__).parent.parent / "scenes" / "primary.xml")
PRIMARY = load_body(PRIMARY_SCENE.build, full=True)

# A table within reach of the pinned upper body, for testing contact and the object log.
REACH_XML = """
<mujoco model="reach">
  <worldbody>
    <geom type="box" size="0.25 0.30 0.02" pos="0.50 -0.60 0.88"/>
    <body name="cube" pos="0.40 -0.54 0.93">
      <freejoint/>
      <geom type="box" size="0.03 0.03 0.03" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
_reach_dir = tempfile.TemporaryDirectory()
(Path(_reach_dir.name) / "reach.xml").write_text(REACH_XML)
REACH_SCENE = load_scene(Path(_reach_dir.name) / "reach.xml")
REACH = load_body(REACH_SCENE.build, full=False)
SETTLE = 0.25  # long enough for a saved file to be noticed and take effect


class WorldTest(unittest.TestCase):
    body = UPPER
    scene = EMPTY_SCENE

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.file = root / "motion.traj"
        self.rollout = Rollout(root / "rollouts", self.scene, self.body)
        self.world = World(self.body, self.file, self.scene.bodies, self.rollout)
        self.elbow = self.body.names.index("right_elbow")

    def tearDown(self):
        self.rollout.close()
        self.dir.cleanup()

    def save(self, text: str) -> None:
        self.file.write_text(text)

    def real(self, joint: str) -> float:
        return self.world.view(None).moments[-1].real[self.body.names.index(joint)]

    def notes(self) -> list[str]:
        return [note.text for note in self.world.view(-1).notes]


class Recording(WorldTest):
    def test_a_moment_every_tenth_and_a_frame_every_quarter_second(self):
        self.world.advance(2.0)
        view = self.world.view(-1)
        self.assertEqual([m.time for m in view.moments], [round(0.1 * i, 1) for i in range(21)])
        for camera in ("head", "outside"):
            self.assertEqual([f.time for f in view.frames if f.camera == camera], [0.25 * i for i in range(9)])
        self.assertTrue(view.frames[0].jpeg.startswith(b"\xff\xd8"))
        self.assertNotEqual(view.frames[0].jpeg, view.frames[1].jpeg)  # two different views

    def test_view_since_a_time_and_now(self):
        self.world.advance(2.0)
        view = self.world.view(1.0)
        self.assertEqual(view.now, 2.0)
        self.assertEqual(view.moments[0].time, 1.1)
        self.assertEqual([(f.time, f.camera) for f in view.frames], [(t, camera) for t in (1.25, 1.5, 1.75, 2.0) for camera in ("head", "outside")])
        latest = self.world.view(None)
        self.assertEqual([m.time for m in latest.moments], [2.0])
        self.assertEqual([(f.time, f.camera) for f in latest.frames], [(2.0, "head"), (2.0, "outside")])
        self.assertEqual(len(self.world.view(1.95).frames), 2)  # always the latest frame of each

    def test_it_follows_the_wall_clock_and_lets_go_when_it_falls_behind(self):
        wall = 1000.0
        self.world.keep_up(wall)
        for _ in range(50):  # the main loop ticks often
            wall += 0.02
            self.world.keep_up(wall)
        self.assertAlmostEqual(self.world.time, 1.0, places=2)
        wall += 9.0  # the machine stalled
        self.world.keep_up(wall)
        self.assertAlmostEqual(self.world.time, 1.1, places=2)
        for _ in range(25):
            wall += 0.02
            self.world.keep_up(wall)
        self.assertAlmostEqual(self.world.time, 1.6, places=2)


class MotionFile(WorldTest):
    def test_saving_puts_the_file_into_effect_while_the_world_runs(self):
        self.world.advance(1.0)
        self.save("@ 2.0 right_elbow 40\n")
        self.world.advance(0.1)
        self.assertEqual(self.notes(), [])  # it waits until the file has stopped changing
        self.world.advance(0.1)
        self.assertEqual(self.notes(), ["motion file in effect, rows up to 2 s"])
        self.world.advance(1.3)
        self.assertAlmostEqual(self.real("right_elbow"), 40, delta=3)
        self.assertIsNone(self.world.view(None).plan_end)

    def test_plan_is_what_the_motor_aimed_for(self):
        self.save("@ 2.2 right_elbow 40\n")
        self.world.advance(2.5)
        moments = {m.time: m for m in self.world.view(-1).moments}
        self.assertAlmostEqual(moments[0.1].plan[self.elbow], 0.0)  # before the file was taken
        self.assertAlmostEqual(moments[1.2].plan[self.elbow], 20.0, places=4)  # halfway from 0.2 to 2.2
        self.assertAlmostEqual(moments[2.5].plan[self.elbow], 40.0)

    def test_editing_mid_motion_carries_on_from_where_it_is(self):
        self.save("@ 4.0 right_elbow 80\n")
        self.world.advance(2.0)
        self.save("@ 4.0 right_elbow 80\n@ 6.0 right_elbow 0\n")
        self.world.advance(4.5)
        plans = [m.plan[self.elbow] for m in self.world.view(-1).moments]
        steps = np.abs(np.diff(plans))
        self.assertLess(steps.max(), 4.1)  # never a jump: at most 40 deg/s for 0.1 s
        self.assertAlmostEqual(self.real("right_elbow"), 0, delta=3)

    def test_rows_that_passed_while_writing_are_skipped(self):
        self.world.advance(3.0)
        self.save("@ 1.0 right_elbow 50\n@ 5.0 right_elbow 30\n")
        self.world.advance(2.5)
        self.assertEqual(self.notes(), ["motion file in effect, rows up to 5 s"])
        self.assertAlmostEqual(self.real("right_elbow"), 30, delta=3)

    def test_a_bare_start_begins_when_the_save_lands_and_edits_do_not_restart_it(self):
        self.world.advance(3.0)
        self.save("@\n+1 right_elbow 40\n+1 right_elbow 0\n")
        self.world.advance(0.7)
        self.assertEqual(self.notes(), ["motion file in effect, @ is 3.2 s, rows up to 5.2 s"])
        self.save("@\n+1 right_elbow 40\n+2 right_elbow 20\n")  # edited while it plays
        self.world.advance(3.0)
        self.assertEqual(self.notes()[1:], ["motion file in effect, rows up to 6.2 s"])
        plans = {m.time: m.plan[self.elbow] for m in self.world.view(-1).moments}
        self.assertAlmostEqual(plans[3.7], 20, places=4)
        self.assertAlmostEqual(plans[4.2], 40, places=4)
        self.assertAlmostEqual(plans[5.2], 30, places=4)
        self.save("@\n+1 right_elbow 40\n+2 right_elbow 20\n@\n+1 right_elbow 40\n")
        self.world.advance(0.3)
        self.assertEqual(self.notes()[-1], "motion file in effect, @ is 6.9 s, rows up to 7.9 s")

    def test_a_refused_file_leaves_the_old_plan_playing(self):
        self.save("@ 2.0 right_elbow 40\n")
        self.world.advance(1.0)
        self.save("@ 2.0 right_elbow 0 right_elbow.stiffness -1\n")
        self.world.advance(1.5)
        refused = self.notes()[-1]
        self.assertTrue(refused.startswith("motion file refused, the previous plan keeps playing: line 1"))
        self.assertIn("outside its limits", refused)
        self.assertAlmostEqual(self.real("right_elbow"), 40, delta=3)

    def test_a_file_that_is_not_text_is_refused_and_the_world_goes_on(self):
        text = "@ 2.0 right_elbow 40\n"
        self.save(text)
        self.world.advance(1.0)
        self.file.write_bytes(b"@ 2.0 right_elbow 0  # 0\xb0\n")  # a degree sign in Latin-1
        self.world.advance(0.3)
        self.assertTrue(self.notes()[-1].startswith("motion file refused, the previous plan keeps playing: it cannot be read"))
        self.save(text)  # the same as before the bad one: it is in effect, and says so
        self.world.advance(1.2)
        self.assertIn("in effect", self.notes()[-1])
        self.assertAlmostEqual(self.real("right_elbow"), 40, delta=3)

    def test_a_target_past_the_limit_stops_at_the_limit(self):
        upper = next(j.upper for j in self.world.body.joints if j.name == "right_elbow")
        self.save("@ 1.0 right_elbow 400\n")
        self.world.advance(2.0)
        self.assertIn("in effect", self.notes()[-1])
        elbow = self.world.body.names.index("right_elbow")
        self.assertAlmostEqual(self.world.commanded[elbow], upper)  # plan shows the limit, not 400
        self.assertAlmostEqual(self.real("right_elbow"), upper, delta=3)

    def test_deleting_the_file_holds_where_it_is_commanded(self):
        self.save("@ 4.0 right_elbow 80\n")
        self.world.advance(2.0)
        self.file.unlink()
        self.world.advance(2.0)
        self.assertIn("no rows ahead", self.notes()[-1])
        self.assertAlmostEqual(self.real("right_elbow"), 42, delta=3)  # held where it was aimed at 2.2 s

    def test_no_limit_on_planning_ahead(self):
        self.save("@ 600 right_elbow 60\n")
        self.world.advance(1.0)
        self.assertEqual(self.world.view(None).plan_end, 600)


class Rollouts(WorldTest):
    def test_everything_is_written_as_it_happens(self):
        self.save("@ 1.0 right_elbow 30\n")
        self.world.advance(1.5)
        self.save("@ 1.0 right_elbow 30\n@ 2.0 right_elbow.stiffness -1\n")
        self.world.advance(1.0)
        self.rollout.close()
        folder = self.rollout.dir
        state = (folder / "state.log").read_text().splitlines()
        self.assertTrue(state[0].startswith("@ 0.0 plan waist_yaw "))
        self.assertTrue(state[1].startswith("@ 0.0 real waist_yaw "))
        self.assertIn("right_index_PIP", state[0])  # every joint
        self.assertEqual(len(list((folder / "frames").glob("*_head.jpg"))), 11)  # 0.0 to 2.5 s
        self.assertEqual(len(list((folder / "frames").glob("*_outside.jpg"))), 11)
        log = (folder / "motion.log").read_text()
        self.assertIn("### 0.2 s: motion file in effect, rows up to 1 s\n@ 1.0 right_elbow 30\n", log)
        self.assertIn("### 1.7 s: motion file refused", log)
        meta = json.loads((folder / "meta.json").read_text())
        self.assertEqual((meta["scene"], meta["body"], meta["joints"]), ("empty", "upper", 63))

    def test_a_light_one_can_start_late_and_has_no_pictures(self):
        self.save("@ 3.0 right_elbow 30\n")
        self.world.advance(1.0)
        light = Rollout(self.rollout.dir.parent, self.scene, self.body, light=True)
        self.world.record(light)
        self.world.advance(1.0)
        light.chat([{"type": "prompt", "t": 0.5, "text": "hi", "model": "Opus", "effort": "low"}, {"type": "result", "t": 1.0, "images": ["abc"]}])
        light.close()
        self.assertFalse((light.dir / "frames").exists())
        state = gzip.open(light.dir / "state.log.gz", "rt").read()
        self.assertTrue(state.startswith("@ 1.1 plan waist_yaw "), state[:40])
        self.assertIn("right_index_PIP", state.splitlines()[0])  # every joint, though it starts late
        self.assertIn("### 0.2 s: motion file in effect, rows up to 3 s\n@ 3.0 right_elbow 30\n", gzip.open(light.dir / "motion.log.gz", "rt").read())
        self.assertNotIn("abc", (light.dir / "chat.jsonl").read_text())
        asked = json.loads((light.dir / "meta.json").read_text())["commands"]
        self.assertEqual(asked, [{"sim_time": 0.5, "command": "hi", "model": "Opus", "effort": "low"}])

    def test_the_world_goes_on_when_it_cannot_be_written(self):
        with mock.patch.object(self.rollout, "moment", side_effect=OSError("disk full")), mock.patch("builtins.print"):
            self.world.advance(1.0)
        self.assertAlmostEqual(self.world.time, 1.0)
        self.assertEqual((self.world.rollout, self.world.rollout_error), (None, "disk full"))


class Speech(WorldTest):
    def setUp(self):
        super().setUp()
        self.said = []  # what reached the voice, and when
        self.world.voice = lambda words: self.said.append((self.world.time, words))

    def test_words_are_said_when_their_row_comes_and_noted(self):
        self.save('@ 1.0 right_elbow 30 say "this one?"\n@ 1.5 say "got it"\n')
        self.world.advance(2.0)
        self.assertEqual(self.said, [(1.0, "this one?"), (1.5, "got it")])
        self.assertEqual(self.notes()[1:], ['said "this one?"', 'said "got it"'])
        self.rollout.close()
        self.assertIn('### 1.0 s: said "this one?"', (self.rollout.dir / "motion.log").read_text())

    def test_words_that_passed_are_not_said_and_a_new_file_replaces_the_rest(self):
        self.world.advance(1.0)
        self.save('@ 0.5 say "too late"\n@ 2.0 say "old plan"\n@ 3.0 say "kept"\n')
        self.world.advance(0.5)
        self.save('@ 3.0 say "new plan"\n')
        self.world.advance(3.0)
        self.assertEqual([words for _, words in self.said], ["new plan"])

    def test_a_refused_file_keeps_the_old_words(self):
        self.save('@ 2.0 say "still said"\n')
        self.world.advance(1.0)
        self.save('@ 2.0 say "never" right_elbow.stiffness -1\n')
        self.world.advance(1.5)
        self.assertEqual([words for _, words in self.said], ["still said"])


class Format(unittest.TestCase):
    names = ["a", "b"]

    def moment(self, time, plan, real, touch=(0.0,)):
        return Moment(time, np.array(plan), np.array(real), None, np.array(touch))

    def test_plan_and_real_line_up_and_list_only_changes(self):
        moments = [
            self.moment(0.0, [0, 0], [0, 0]),
            self.moment(0.1, [10, 0], [9.5, 0]),
            self.moment(0.2, [10, 0], [10, 0]),  # only a's real moved: still on both lines
            self.moment(0.3, [10, 0], [10, 0], touch=(1.2,)),  # only touch: a real line alone
            self.moment(0.4, [10, 0], [10, 0], touch=(1.2,)),  # nothing changed: no lines
        ]
        text = format_moments(self.names, moments, ["touch_x"])
        self.assertEqual(
            text.splitlines(),
            [
                "@ 0.0 plan a 0.0 b 0.0",
                "@ 0.0 real a 0.0 b 0.0 touch_x 0.0",
                "@ 0.1 plan a 10.0",
                "@ 0.1 real a 9.5",
                "@ 0.2 plan a 10.0",
                "@ 0.2 real a 10.0",
                "@ 0.3 real touch_x 1.2",
            ],
        )


class FullBody(WorldTest):
    body = FULL

    def pelvis(self) -> dict[str, float]:
        base = self.world.view(None).moments[-1].base
        return dict(zip(["roll", "pitch", "yaw", "height"], base))

    def test_it_stands_and_its_soles_carry_its_weight(self):
        self.world.advance(1.0)
        self.assertAlmostEqual(self.pelvis()["height"], 1.04, delta=0.01)
        touch = dict(zip(self.body.touch_names, self.world.view(None).moments[-1].touch))
        soles = sum(touch[f"touch_{side}_{part}"] for side in ("left", "right") for part in ("heel", "toe"))
        weight = self.body.model.body_subtreemass[0] * 9.81
        self.assertAlmostEqual(soles, weight, delta=0.1 * weight)
        self.assertEqual(touch["touch_left_palm"], 0.0)
        shear = sum(touch[f"shear_{side}_{part}"] for side in ("left", "right") for part in ("heel", "toe"))
        self.assertLess(shear, 0.1 * weight)  # standing still: pressed, hardly dragged

    def test_it_can_squat(self):
        bend = "{s}_hip_pitch -20 {s}_knee 40 {s}_ankle_pitch -20"
        self.save(f"@ 3.0 {bend.format(s='left')} {bend.format(s='right')}\n")
        self.world.advance(4.0)
        self.assertLess(self.pelvis()["height"], 1.0)
        self.assertLess(abs(self.pelvis()["pitch"]), 10)  # still upright

    def test_it_can_fall_and_feels_how_it_lies(self):
        upright = self.world.view(None).moments[-1].gravity
        self.assertAlmostEqual(upright[2], -1.0, delta=0.01)  # the pelvis feels gravity straight down
        self.save("@ 0.7 left_hip_pitch -80 right_hip_pitch -80\n")
        self.world.advance(3.0)
        self.assertLess(self.pelvis()["height"], 0.6)
        now = self.world.view(None).moments[-1]
        self.assertGreater(now.gravity[2], -0.7)  # the torso is no longer upright
        touch = dict(zip(self.body.touch_names, now.touch))
        body_skin = [n for n in touch if not n.endswith(("heel", "toe")) and not any(f in n for f in ("thumb", "index", "middle", "ring", "pinky", "palm"))]
        self.assertGreater(max(touch[n] for n in body_skin), 1.0, "it should feel the floor with more than hands and feet")

    def test_the_whole_body_has_skin_and_none_of_it_touches_at_rest(self):
        self.assertEqual(len(self.body.touch_patches), 39)
        self.assertEqual(len(self.body.touch_names), 78)
        for name in ("touch_right_index_tip", "touch_right_index_base", "shear_right_index_tip", "touch_head", "touch_chest", "touch_back", "touch_pelvis_back", "touch_left_shin", "touch_right_forearm"):
            self.assertIn(name, self.body.touch_names)
        self.world.advance(1.0)
        touch = dict(zip(self.body.touch_names, self.world.view(None).moments[-1].touch))
        self.assertEqual({n: v for n, v in touch.items() if v > 0 and not n.endswith(("heel", "toe"))}, {})


class Primary(WorldTest):
    body = PRIMARY
    scene = PRIMARY_SCENE

    def test_the_world_settles_and_the_robot_stands_in_it_untouched(self):
        start = {name: self.world.data.xpos[self.world.model.body(name).id].copy() for name in self.scene.bodies}
        self.world.advance(3.0)
        for name, position in start.items():
            moved = np.linalg.norm(self.world.data.xpos[self.world.model.body(name).id] - position)
            self.assertLess(moved, 0.005, f"{name} should rest where it was placed")
        moment = self.world.view(None).moments[-1]
        self.assertGreater(moment.base[3], 1.0, "the robot should still be standing")
        touched = {n for n, v in zip(self.body.touch_names, moment.touch) if v > 0}
        self.assertEqual({n for n in touched if not n.endswith(("heel", "toe"))}, set())


class Reach(WorldTest):
    body = REACH
    scene = REACH_SCENE

    def test_a_hand_pushes_the_cube_and_the_truth_is_logged_privately(self):
        # Turn to the table, bring the right hand down beside the cube, then sweep it left toward the target.
        hover = "waist_yaw -36 waist_pitch 15 right_shoulder_pitch -71 right_shoulder_roll -20 right_shoulder_yaw -49 right_elbow 96"
        beside = "waist_yaw -36 waist_pitch 28 right_shoulder_pitch -71 right_shoulder_roll -20 right_shoulder_yaw -49 right_elbow 96"
        across = "waist_yaw -36 waist_pitch 15 right_shoulder_pitch -61 right_shoulder_roll -6 right_shoulder_yaw -45 right_elbow 103"
        self.save(f"@ 1.5 {hover}\n@ 2.5 {beside}\n@ 3.0 {beside}\n@ 5.0 {across}\n")
        self.world.advance(5.0)
        right = [i for i, name in enumerate(self.body.touch_names) if name.startswith("touch_right_")]
        felt = max(m.touch[right].max() for m in self.world.view(-1).moments)
        self.assertGreater(felt, 0.1, "the right hand should have felt the cube")
        dragged = [i for i, name in enumerate(self.body.touch_names) if name.startswith("shear_right_")]
        self.assertGreater(max(m.touch[dragged].max() for m in self.world.view(-1).moments), 0.1, "sweeping the cube drags along the skin")

        self.rollout.close()
        poses = (self.rollout.dir / "objects.log").read_text().splitlines()
        self.assertEqual(poses[0].split()[:4], ["t", "cube_x", "cube_y", "cube_z"])
        self.assertEqual(len(poses), 1 + 51)
        start_y, end_y = float(poses[1].split()[2]), float(poses[-1].split()[2])
        self.assertGreater(end_y - start_y, 0.02, "the hand should have pushed the cube")


if __name__ == "__main__":
    unittest.main()
