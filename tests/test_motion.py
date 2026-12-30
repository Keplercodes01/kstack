"""Run with: .venv/bin/python -m unittest discover tests"""

import unittest

import numpy as np

from kstack import motion
from kstack.body import load_body

BODY = load_body(full=False)
CHANNELS = BODY.channels
NAMES = [c.name for c in CHANNELS]
ELBOW = NAMES.index("right_elbow")
REST = BODY.default_command(np.zeros(len(BODY.joints)))


def plan(text, now=0.0, current=None):
    return motion.plan(motion.parse(text, NAMES), CHANNELS, now, REST if current is None else current)


class Parse(unittest.TestCase):
    def test_rows_comments_and_blank_lines(self):
        rows = motion.parse("# hi\n\n@ 0.5 right_elbow 45 left_elbow 10  # note\n", NAMES)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].time, 0.5)
        self.assertEqual(rows[0].targets, (("right_elbow", 45.0), ("left_elbow", 10.0)))

    def test_refusals_name_the_line(self):
        cases = {
            "@ 1 right_elbow 10\n@ 1 right_elbow 20": "line 2",
            "@ 1 j1 10": "unknown joint or channel 'j1'",
            "@ 1 right_elbow.force 10": "unknown joint or channel",
            "@ 1 right_elbow": "line 1",
            "1 right_elbow 10": "must start with '@",
            "@ 1 right_elbow ten": "not a number",
            "@ 1 right_elbow 10 right_elbow 20": "appears twice",
            '@ 1 say "hi" say "again"': "'say' appears twice",
            '@ 1 say "  "': "say has no words",
            "@ 1 say hello": "in double quotes",
            '@ 1 right_elbow 10 say "hello': "not closed",
            '@ 1 right_elbow "10"': "in double quotes",
            '@ 1 say "hi" right_elbow': "line 1",
            'say "hi"': "must start with '@",
            "+0.5 right_elbow 10": "no row before it",
            "@\n+0 right_elbow 10": "above 0",
            "@\n+x right_elbow 10": "not a number",
            "@\n+0.5 right_elbow": "line 2",
            "@ right_elbow 10": "stands alone",
            '@ say "hi"': "stands alone",
            "@ +0.5 right_elbow 10": "stands alone",
        }
        for text, expected in cases.items():
            with self.assertRaises(motion.MotionError) as caught:
                motion.parse(text, NAMES)
            self.assertIn(expected, str(caught.exception))

    def test_a_row_can_speak(self):
        rows = motion.parse(
            '@ 1 right_elbow 30 say "this one? # not a comment"  # a comment\n'
            '@ 2 say "got it"\n'
            '@ 3 say "and" right_elbow 0\n'
            "@ 4 right_elbow 10\n",
            NAMES,
        )
        self.assertEqual([row.speech for row in rows], ["this one? # not a comment", "got it", "and", None])
        self.assertEqual([row.targets for row in rows], [
            (("right_elbow", 30.0),), (), (("right_elbow", 0.0),), (("right_elbow", 10.0),)
        ])


class Start(unittest.TestCase):
    """A bare '@': the world fills in when it starts."""

    BLOCK = "@\n+0.8 right_elbow 40\n+0.5 right_elbow 0\n"

    def times(self, text, now, before=()):
        return [row.time for row in motion.parse(text, NAMES, now, before)]

    def test_it_starts_when_the_save_lands_and_no_row_is_lost(self):
        self.assertEqual(self.times(self.BLOCK, 15.3), [15.3, 16.1, 16.6])
        self.assertEqual(self.times("@ 12 right_elbow 5\n" + self.BLOCK, 15.3), [12, 15.3, 16.1, 16.6])
        self.assertEqual(self.times("@\n+ 0.8 right_elbow 40", 15.3), [15.3, 16.1])  # a space after + is fine

    def test_it_waits_for_the_rows_before_it(self):
        self.assertEqual(self.times("@ 12 right_elbow 5\n" + self.BLOCK, 11.0), [12, 12, 12.8, 13.3])

    def test_plus_counts_from_a_timed_row_too(self):
        self.assertEqual(self.times("@ 12 right_elbow 5\n+0.5 right_elbow 9\n@ 14 right_elbow 0", 11.0), [12, 12.5, 14])

    def test_once_begun_it_keeps_its_time_while_its_opening_row_stays(self):
        before = motion.starts(motion.parse(self.BLOCK, NAMES, 10.0))
        self.assertEqual(self.times("@\n+0.8  right_elbow 40 # same\n+0.7 right_elbow 5", 10.5, before), [10, 10.8, 11.5])
        self.assertEqual(self.times("@\n+0.8 right_elbow 41", 10.5, before), [10.5, 11.3])  # a new motion
        self.assertEqual(self.times(self.BLOCK * 2, 20.0, before), [10, 10.8, 11.3, 20, 20.8, 21.3])  # again

    def test_one_still_waiting_moves_up_when_the_rows_before_it_go(self):
        before = motion.starts(motion.parse("@ 12 right_elbow 5\n" + self.BLOCK, NAMES, 11.0))
        self.assertEqual(self.times(self.BLOCK, 11.5, before), [11.5, 12.3, 12.8])

    def test_a_repeated_motion_plays_on_when_an_old_copy_is_deleted(self):
        wave, nod, new = self.BLOCK, "@\n+1 head_pitch 9\n", "@\n+1 left_elbow 9\n"
        opening = {wave: "+0.8 right_elbow 40", nod: "+1 head_pitch 9", new: "+1 left_elbow 9"}

        def began(blocks, now, *before):
            rows = motion.parse("".join(blocks), NAMES, now, [(opening[block], time) for block, time in before])
            return [row.time for row in rows if row.opening is not None]

        # the first is over, the second plays: the one left is the second
        self.assertEqual(began([wave], 20.5, (wave, 10), (wave, 20)), [20])
        self.assertEqual(began([wave, new], 20.5, (wave, 10), (wave, 20)), [20, 21.3])
        self.assertEqual(began([wave, wave], 20.5, (wave, 10), (wave, 20), (wave, 21.3)), [20, 21.3])
        # tidied and gone on with in one save
        self.assertEqual(began([wave, nod], 30.5, (wave, 10), (nod, 20), (wave, 30)), [30, 31.3])
        self.assertEqual(began([nod, wave, wave], 30.5, (nod, 5), (wave, 10), (nod, 20), (wave, 30)), [20, 30, 31.3])
        # one that is over is deleted from the middle: another motion is still above it
        five = [(wave, 165.4), (wave, 168.3), (wave, 171.2), (wave, 174.1), (wave, 177.0)]
        self.assertEqual(began([nod] + [wave] * 4, 173.0, (nod, 163.6), *five)[2:4], [171.2, 173])
        self.assertEqual(len(began([nod] + [wave] * 4, 173.0, (nod, 163.6), *five)), 5)
        # a copy still to come is deleted: the one playing plays on
        self.assertEqual(began([wave], 10.5, (wave, 10), (wave, 11.3)), [10])
        self.assertEqual(began([wave, nod], 20.5, (wave, 10), (nod, 20), (wave, 21)), [10, 20])

    def test_joints_hold_until_a_start_still_to_come(self):
        paths = plan("@ 2 left_elbow 10\n@\n+1 right_elbow 40\n+1 left_elbow 0")
        for time, expected in [(1.0, 0), (2.0, 0), (2.5, 20), (3.0, 40)]:
            self.assertAlmostEqual(motion.sample(paths, time)[ELBOW], expected)
        self.assertAlmostEqual(motion.sample(paths, 3.0)[NAMES.index("left_elbow")], 5)  # overlaps the other elbow


class Plan(unittest.TestCase):
    def test_linear_between_rows_and_hold_after(self):
        paths = plan("@ 1.0 right_elbow 40\n@ 2.0 right_elbow 80")
        for time, expected in [(0.0, 0), (0.5, 20), (1.0, 40), (1.5, 60), (2.0, 80), (9.0, 80)]:
            self.assertAlmostEqual(motion.sample(paths, time)[ELBOW], expected)

    def test_unmentioned_channels_hold(self):
        paths = plan("@ 1.0 right_elbow 40")
        others = np.delete(motion.sample(paths, 1.0) - REST, ELBOW)
        self.assertTrue(np.all(others == 0))

    def test_motor_channels_interpolate_and_only_the_gains_are_checked(self):
        torque = NAMES.index("right_elbow.torque")
        self.assertAlmostEqual(motion.sample(plan("@ 1.0 right_elbow.torque 10"), 0.5)[torque], 5.0)
        self.assertAlmostEqual(motion.sample(plan("@ 1.0 right_elbow.torque 999"), 1.0)[torque], 999)  # the motor clips it
        for text in ("@ 1.0 right_elbow.stiffness -1", "@ 1.0 right_elbow.damping 1e9"):
            with self.assertRaises(motion.MotionError) as caught:
                plan(text)
            self.assertIn("is outside its limits", str(caught.exception))

    def test_rows_that_have_passed_are_ignored(self):
        """A row can pass while the agent is still writing; the motion goes on from
        where it is commanded now to the next row still to come."""
        current = REST.copy()
        current[ELBOW] = 20
        paths = plan("@ 1.0 right_elbow 999\n@ 2.0 right_elbow 50\n@ 4.0 right_elbow 30", now=3.0, current=current)
        self.assertAlmostEqual(motion.sample(paths, 3.0)[ELBOW], 20)
        self.assertAlmostEqual(motion.sample(paths, 3.5)[ELBOW], 25)
        self.assertAlmostEqual(motion.sample(paths, 4.0)[ELBOW], 30)

    def test_replanning_mid_motion_does_not_change_the_path(self):
        text = "@ 2.0 right_elbow 80"
        whole = plan(text)
        resumed = plan(text, now=1.0, current=motion.sample(whole, 1.0))
        self.assertAlmostEqual(motion.sample(resumed, 1.5)[ELBOW], motion.sample(whole, 1.5)[ELBOW])

    def test_a_target_past_the_joint_limit_stops_at_the_limit(self):
        """Taken, not refused; the motor aims at the limit instead, as a real controller does."""
        upper = CHANNELS[ELBOW].upper
        paths = plan("@ 1.0 right_elbow 200")
        limits = motion.bounds(CHANNELS)
        self.assertAlmostEqual(motion.sample(paths, 1.0, limits)[ELBOW], upper)
        self.assertAlmostEqual(motion.sample(paths, 0.5, limits)[ELBOW], min(100, upper))  # on time until the limit

    def test_a_refusal_names_the_line(self):
        with self.assertRaises(motion.MotionError) as caught:
            plan("@ 1.0 right_elbow 30\n@ 2.0 right_elbow.stiffness -1")
        self.assertIn("line 2", str(caught.exception))

    def test_a_fast_move_is_taken(self):
        """No speed limit: the motors make a fast move as fast as their torque allows."""
        paths = plan("@ 1.0 right_elbow 0\n@ 1.01 right_elbow 100")
        self.assertAlmostEqual(motion.sample(paths, 1.01)[ELBOW], 100)
        paths = plan("@ 1.01 right_elbow 100", now=1.0)  # a save that lands just before its row
        self.assertAlmostEqual(motion.sample(paths, 1.01)[ELBOW], 100)


if __name__ == "__main__":
    unittest.main()
