"""Every robot in robots.py, with each of its hands. A new robot is tested by being listed there.

Run with: .venv/bin/python -m unittest discover tests"""

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from console.__main__ import OFFERED, choose
from kstack.body import GRAVITY_NAMES, load_body
from kstack.robots import ROBOTS, pick
from kstack.scenes import WORLDS
from kstack.tools import Tools
from kstack.world import World


class Robot:
    """What must hold for any robot with any of its hands."""

    robot: str
    hands: str

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def world(self, full: bool = True) -> World:
        return World(load_body(full=full, robot=self.robot, hands=self.hands), Path(self.dir.name) / "motion.traj")

    def test_it_stands_by_itself_and_only_its_soles_touch(self):
        world = self.world()
        world.advance(4.0)
        body = world.body
        roll, pitch, yaw, height = body.base(world.data)
        self.assertLess(max(abs(roll), abs(pitch), abs(yaw)), 4)
        self.assertAlmostEqual(height, body.height, delta=0.02)
        touch = dict(zip(body.touch_names, body.touch(world.data)))
        soles = sum(touch[f"touch_{side}_{part}"] for side in ("left", "right") for part in ("heel", "toe"))
        weight = body.model.body_subtreemass[0] * 9.81
        self.assertAlmostEqual(soles, weight, delta=0.1 * weight)
        self.assertEqual({n for n, v in touch.items() if v > 0 and not n.endswith(("heel", "toe"))}, set())

    def test_it_can_squat(self):
        world = self.world()
        bend = " ".join(f"{side}_hip_pitch -20 {side}_knee 40 {side}_ankle_pitch -20" for side in ("left", "right"))
        world.motion_file.write_text(f"@ 3.0 {bend}\n")
        world.advance(4.5)
        self.assertIn("in effect", world.view(-1).notes[0].text)
        roll, pitch, _, height = world.body.base(world.data)
        self.assertLess(height, world.body.height - 0.02)
        self.assertLess(max(abs(roll), abs(pitch)), 10)

    def test_its_eyes_are_in_its_face_looking_level_ahead(self):
        world = self.world()
        model, data, camera = world.model, world.data, world.model.camera("head").id
        own = [g for g in range(model.ngeom) if model.geom_bodyid[g]]
        top = max(data.geom_xpos[g][2] + (np.abs(data.geom_xmat[g].reshape(3, 3)) @ model.geom_aabb[g][3:])[2] for g in own)
        self.assertAlmostEqual(data.cam_xpos[camera][2] / top, 0.94, delta=0.03)
        ahead = -data.cam_xmat[camera].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(ahead, [1, 0, 0], atol=1e-6)

    def test_every_part_of_its_skin_is_solid(self):
        world = self.world()
        model = world.model
        solid = {int(model.geom_bodyid[g]) for g in range(model.ngeom) if model.geom_contype[g]}
        for patch in world.body.touch_patches:
            self.assertTrue(patch.bodies & solid, f"{patch.name} would pass through everything")

    def test_every_joint_holds_at_the_stiffest_and_the_softest(self):
        world = self.world(full=False)
        joints = world.body.joints
        for gain in (4.0, 0.0):
            row = " ".join(f"{j.name}.stiffness {0.999 * gain * j.stiffness:.6g} {j.name}.damping {0.999 * gain * j.damping:.6g}" for j in joints)
            world.motion_file.write_text(f"@ {world.time + 0.5} {row}\n")
            world.advance(2.0)
            self.assertIn("in effect", world.view(-1).notes[-1].text)
            self.assertTrue(np.isfinite(world.data.qpos).all())
            self.assertEqual(world.data.warning.number.sum(), 0, "the simulation blew up")
            if gain:
                self.assertLess(np.abs(world.data.qvel).max(), 0.5, "it should hold still, not shake")

    def test_its_fingers_move(self):
        world = self.world(full=False)
        body = world.body
        fingers = [j for j, finger in zip(body.joints, body.finger_joints) if finger]
        self.assertEqual(bool(fingers), bool(body.hand.fingers))
        if not fingers:
            return
        goals = {j.name: 0.3 * (j.upper if j.upper >= -j.lower else j.lower) for j in fingers if j.name.startswith("left")}
        world.motion_file.write_text("@ 1.5 " + " ".join(f"{n} {v:.2f}" for n, v in goals.items()) + "\n")
        world.advance(2.5)
        real = dict(zip(body.names, body.measured(world.data)))
        for name, goal in goals.items():
            self.assertAlmostEqual(real[name], goal, delta=4, msg=name)

    def test_what_the_agent_reads_fits_the_body(self):
        world = self.world()
        body, tools = world.body, Tools(world, world.motion_file.parent)
        guide, spec = tools.instructions(), tools.body()
        self.assertNotIn("{", guide)  # every blank was filled in
        self.assertIn(body.robot.label, spec)
        self.assertIn(f"{len(body.joints)} joints", spec)
        for joint in body.joints:
            self.assertIn(f'"joint": "{joint.name}"', spec)
        self.assertIn(body.hand.words, guide)
        self.assertEqual("a neck" in guide, body.has_neck)
        self.assertEqual("move your head" in guide, body.has_neck)
        self.assertEqual("in mm" in guide, any(j.slides for j in body.joints))
        self.assertEqual("fingers=true" in guide, bool(body.hand.fingers))
        reply = tools.watch()[0]
        for name in (*GRAVITY_NAMES, "touch_left_palm", "touch_head", "pelvis_height"):
            self.assertIn(f" {name} ", reply)


for _robot, _about in ROBOTS.items():  # one test class each: H2PlusSharpa, G1Dex3, ...
    for _hands in _about.hands:
        _name = f"{_robot}_{_hands}".title().replace("_", "")
        globals()[_name] = type(_name, (Robot, unittest.TestCase), {"robot": _robot, "hands": _hands, "__module__": __name__})


class Gripper(unittest.TestCase):
    def test_it_holds_a_block_with_its_fingers_in_millimetres(self):
        def block(spec):
            body = spec.worldbody.add_body(name="block", pos=[0.365, 0.149, 0.895])
            body.add_freejoint()
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.015, 0.015, 0.03], mass=0.05)

        body = load_body(block, robot="g1", hands="dex1")
        finger = body.joints[body.names.index("left_dex1_finger_joint_1")]
        self.assertEqual((finger.unit, finger.force, round(finger.lower), round(finger.upper, 1)), ("mm", "N", -20, 24.5))
        units = {channel.name: channel.unit for channel in body.channels}
        self.assertEqual(units["left_dex1_finger_joint_1.stiffness"], "N/mm")
        with tempfile.TemporaryDirectory() as folder:
            world = World(body, Path(folder) / "motion.traj")
            # closed at once: the block starts in mid-air between the fingers
            world.commanded[[i for i, name in enumerate(body.names) if name.startswith("left_dex1")]] = -12.0
            world.advance(3.0)
        self.assertGreater(world.data.body("block").xpos[2], 0.85, "the gripper should have caught the block")
        touch = dict(zip(body.touch_names, body.touch(world.data)))
        for n in (1, 2):
            self.assertGreater(touch[f"touch_left_finger_{n}_tip"], 1.0)


class Picking(unittest.TestCase):
    def test_a_robot_or_hand_that_does_not_exist_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown robot"):
            pick("atlas")
        with self.assertRaisesRegex(ValueError, "it has dex3, dex1, rigid"):
            pick("g1", "sharpa")


class ConsoleChoice(unittest.TestCase):
    starts = {"plain": [], "primary": ["middle", "kitchen"], "bridge": []}
    now = {"world": "primary", "start": "kitchen", "robot": "g1", "hands": "dex1", "body": "upper"}

    def choose(self, asked: dict) -> dict | None:
        return choose(self.now, asked, WORLDS, self.starts)

    def test_the_page_offers_every_robot_with_its_own_hands(self):
        self.assertEqual({name: list(robot["hands"]) for name, robot in OFFERED.items()}, {n: list(r.hands) for n, r in ROBOTS.items()})

    def test_new_world_keeps_the_choice_and_a_dropdown_changes_its_part(self):
        self.assertEqual(self.choose({}), self.now)
        for part, value in (("start", "middle"), ("hands", "rigid"), ("body", "full")):
            self.assertEqual(self.choose({part: value}), {**self.now, part: value})

    def test_another_world_begins_at_its_own_first_start(self):
        self.assertEqual(self.choose({"world": "plain"}), {**self.now, "world": "plain", "start": ""})
        self.assertEqual(choose({**self.now, "world": "plain", "start": ""}, {"world": "primary"}, WORLDS, self.starts)["start"], "middle")

    def test_another_robot_comes_with_its_own_hands(self):
        self.assertEqual(self.choose({"robot": "h2_plus"}), {**self.now, "robot": "h2_plus", "hands": "sharpa"})

    def test_nonsense_is_refused(self):
        for asked in ({"world": "moon"}, {"start": "moon"}, {"world": "plain", "start": "kitchen"}, {"world": "/etc/passwd"}, {"robot": "atlas"}, {"hands": "sharpa"}, {"body": "half"}, {"robot": ["g1"]}, {"hands": {}}):
            self.assertIsNone(self.choose(asked), asked)


if __name__ == "__main__":
    unittest.main()
