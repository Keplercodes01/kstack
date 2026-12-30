"""The worlds that come with kstack, with every robot.

Run with: .venv/bin/python -m unittest discover tests"""

import json
import re
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from kstack import DATA
from kstack.body import Body, load_body
from kstack.robots import ROBOTS
from kstack.scenes import PREFIX, WORLDS, load_scene, scene_file
from kstack.spec import body_spec
from kstack.world import World

STANDS_CLEAR = ("heel", "toe")


class Worlds(unittest.TestCase):
    def test_each_is_found_by_name_and_every_file_is_listed(self):
        self.assertEqual({path.stem for path in (DATA / "scenes").glob("*.xml")}, set(WORLDS))
        for name in WORLDS:
            self.assertEqual(load_scene(scene_file(name)).name, name)
        self.assertEqual(scene_file("my/own.xml"), Path("my/own.xml"))

    def test_a_start_is_found_by_name_and_the_first_is_the_default(self):
        room, plain = load_scene(scene_file("primary")), load_scene(scene_file("plain"))
        self.assertEqual(list(room.starts), ["middle", "kitchen", "living", "dojo", "platform"])
        self.assertEqual(room.start(), (0.0, 0.0, 0.0))
        self.assertEqual(room.start("living")[2], 90.0)
        self.assertEqual(plain.start(), (0.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "it has middle, kitchen"):
            room.start("moon")

    def test_the_body_is_told_which_way_it_faces_at_every_start(self):
        room = load_scene(scene_file("primary"))
        for name in room.starts:
            for full in (False, True):
                body = load_body(room.build, full=full, start=room.start(name))
                data = mujoco.MjData(body.model)
                mujoco.mj_forward(body.model, data)
                pelvis = body.model.body(body.pelvis).id
                turn, text = data.xmat[pelvis].reshape(3, 3), body_spec(body)
                if room.start(name)[2] == 0:
                    self.assertIn("with the same axes as the world", text)
                else:
                    said = re.search(r"your forward, points along world (\[.*?\]), and its y axis, your left, along world (\[.*?\])", text)
                    np.testing.assert_allclose([json.loads(said[1]), json.loads(said[2])], turn.T[:2], atol=1e-3)
                    self.assertNotIn("x forward", text)
                camera = json.loads(next(line for line in text.splitlines() if "pos_from_pelvis_world_axes" in line))
                real = data.cam_xpos[body.model.camera("outside").id] - data.xpos[pelvis]
                np.testing.assert_allclose(camera["pos_from_pelvis_world_axes"], real, atol=1e-3)

    def test_a_scene_may_have_a_motor_which_is_not_one_of_the_robots(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fan.xml"
            path.write_text('''<mujoco model="fan"><worldbody><body name="fan" pos="2 0 1"><joint name="fan" axis="0 0 1"/>
                <geom type="box" size="0.2 0.02 0.01" mass="1"/></body></worldbody>
                <actuator><general joint="fan" gaintype="fixed" gainprm="0" biastype="affine" biasprm="0.2 0 -0.1"/></actuator></mujoco>''')
            body = load_body(load_scene(path).build)
        self.assertEqual(body.names, load_body().names)
        self.assertNotIn("fan", body_spec(body))
        world = World(body, Path("/nonexistent/motion.traj"))
        world.advance(3.0)
        self.assertAlmostEqual(float(world.data.joint(PREFIX + "fan").qvel[0]), 2.0, delta=0.1)


class Standing(unittest.TestCase):
    def settles(self, robot: str) -> None:
        for name in WORLDS:
            scene = load_scene(scene_file(name))
            for start in scene.starts or [None]:
                with self.subTest(world=name, start=start, robot=robot):
                    body = load_body(scene.build, full=True, robot=robot, start=scene.start(start))
                    world = World(body, Path("/nonexistent/motion.traj"), scene.bodies)
                    before = world.object_poses().reshape(-1, 7)[:, :3]
                    world.advance(3.0)
                    moved = np.linalg.norm(world.object_poses().reshape(-1, 7)[:, :3] - before, axis=1)
                    self.assertLess(max(moved, default=0.0), 0.005, "everything should rest where it was placed")
                    base = body.base(world.data)
                    self.assertGreater(base[3], body.height - 0.03, "the robot should still be standing")
                    self.assertLess(abs((base[2] - scene.start(start)[2] + 180) % 360 - 180), 2, "facing the way it was put")
                    touched = {n for n, v in zip(body.touch_names, body.touch(world.data)) if v > 0}
                    self.assertEqual({n for n in touched if not n.endswith(STANDS_CLEAR)}, set())

    def test_every_robot_is_listed(self):
        self.assertEqual({name.removeprefix("test_settles_") for name in dir(self) if name.startswith("test_settles_")}, set(ROBOTS))

    def test_settles_h2_plus(self):
        self.settles("h2_plus")

    def test_settles_h2(self):
        self.settles("h2")

    def test_settles_g1(self):
        self.settles("g1")


class Reaching(unittest.TestCase):
    """What stands in front of a start can be used without a step, with every hand."""

    def reaches(self, place: str, names: tuple[str, ...], but: tuple[str, str] | None = None, **how) -> None:
        scene = load_scene(scene_file("primary"))
        for robot, about in ROBOTS.items():
            for hands in about.hands:
                if (robot, hands) == but:
                    continue
                body = load_body(scene.build, robot=robot, hands=hands, start=scene.start(place))
                for name in names:
                    with self.subTest(robot=robot, hands=hands, object=name):
                        self.assertTrue(touches(self, body, scene.bodies, PREFIX + name, scene.start(place), **how))

    def test_on_the_counter(self):
        self.reaches("kitchen", ("white_mug", "apple"))

    def test_the_plate(self):
        self.reaches("kitchen", ("plate",))

    def test_the_pan(self):
        self.reaches("kitchen", ("pan",), but=("h2", "rigid"))  # it cannot get down into the pan without bending its knees

    def test_on_the_side_table(self):
        self.reaches("living", ("orange_book",))

    def test_in_the_dojo(self):
        self.reaches("dojo", ("speed_ball", "bag"), first=(-0.25, 0.0, 0.0))  # from the front: a board is over the ball


class Room(unittest.TestCase):
    def setUp(self):
        self.scene = load_scene(scene_file("primary"))
        self.body = load_body(self.scene.build)
        self.model, self.data = self.body.model, mujoco.MjData(self.body.model)
        self.body.command(self.data, self.body.default_command(self.body.measured(self.data)))

    def run_for(self, seconds: float) -> None:
        end = self.data.time + seconds
        while self.data.time < end:
            mujoco.mj_step(self.model, self.data)

    def test_the_drawer_and_the_cupboard_open_with_a_light_pull_and_stay(self):
        drawer, door = (self.data.joint(PREFIX + name) for name in ("drawer", "cupboard_door"))
        self.run_for(1.0)
        self.assertLess(abs(drawer.qpos[0]), 0.002)
        self.assertLess(abs(door.qpos[0]), 0.02)
        drawer.qfrc_applied[0], door.qfrc_applied[0] = 6.0, 0.4  # 6 N, and a little over 1 N at the handle
        self.run_for(2.0)
        drawer.qfrc_applied[0] = door.qfrc_applied[0] = 0.0
        self.run_for(1.0)
        self.assertGreater(drawer.qpos[0], 0.20)
        self.assertGreater(np.degrees(door.qpos[0]), 80)


def touches(test: unittest.TestCase, body: Body, objects: tuple[str, ...], name: str, start: tuple[float, float, float], first=(0.0, 0.0, 0.16)) -> bool:
    """Reach to `first` from the object, over it unless told otherwise, then onto it, with the hand on its side."""
    with tempfile.TemporaryDirectory() as folder:
        world = World(body, Path(folder) / "motion.traj", objects)
        model, data = world.model, world.data
        thing = model.body(name).id
        at = data.xipos[thing].copy()
        turn = np.radians(start[2])
        facing = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
        side = "left" if (facing.T @ (at - [*start[:2], 0]))[1] > 0 else "right"
        skin = {i for patch in body.touch_patches if patch.name.startswith(f"touch_{side}") for i in patch.bodies}
        over = reach(body, side, at + facing @ first, facing)
        down = reach(body, side, at, facing, over)
        out = reach(body, side, facing @ [0.30, 0.30 if side == "left" else -0.30, 1.05] + [*start[:2], 0], facing)
        rows = [(2.0, out), (4.0, over), (6.0, down)]
        world.motion_file.write_text(
            "".join(f"@ {t} " + " ".join(f"{n} {v:.2f}" for n, v in pose.items()) + "\n" for t, pose in rows)
        )
        for _ in range(140):
            world.advance(0.05)
            for contact in data.contact[: data.ncon]:
                pair = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
                if thing in pair and pair & skin:
                    return True
        test.assertIn("in effect", world.view(-1).notes[0].text)
    return False


def reach(body: Body, side: str, goal: np.ndarray, facing: np.ndarray, start: dict[str, float] | None = None) -> dict[str, float]:
    """Joint angles that bring the end of a hand near `goal`, by damped least squares."""
    model, data = body.model, mujoco.MjData(body.model)
    names = ("waist_yaw", "waist_pitch", f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
    joints = [j for j in body.joints if j.name.startswith(names)]
    adr = [j.qpos_adr for j in joints]
    dofs = [int(model.jnt_dofadr[model.actuator_trnid[j.actuator, 0]]) for j in joints]
    low, high = (np.radians([getattr(j, end) for j in joints]) * 0.97 for end in ("lower", "upper"))
    palm = model.body(body.anatomy.parts[f"{side}_palm"]).id
    mujoco.mj_kinematics(model, data)
    ahead = data.xpos[palm] + facing @ [0.12, 0.0, 0.0]  # at the start every hand points forward
    end = data.xmat[palm].reshape(3, 3).T @ (ahead - data.xpos[palm])
    data.qpos[adr] = np.radians([(start or {}).get(j.name, 0.0) for j in joints])
    turn = np.zeros((3, model.nv))
    for _ in range(300):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        point = data.xpos[palm] + data.xmat[palm].reshape(3, 3) @ end
        mujoco.mj_jac(model, data, turn, None, point, palm)
        j = turn[:, dofs]
        step = j.T @ np.linalg.solve(j @ j.T + 0.01 * np.eye(3), goal - point)
        data.qpos[adr] = np.clip(data.qpos[adr] + np.clip(step, -0.1, 0.1), low, high)
    return {j.name: float(np.degrees(data.qpos[j.qpos_adr])) for j in joints}


class Dojo(unittest.TestCase):
    def test_what_is_hit_comes_back_to_rest_and_the_robot_is_left_standing(self):
        scene = load_scene(scene_file("primary"))
        for robot in ROBOTS:
            with self.subTest(robot=robot, start=scene.start("dojo")):
                body = load_body(scene.build, full=True, robot=robot, start=scene.start("dojo"))
                world = World(body, Path("/nonexistent/motion.traj"), scene.bodies)
                data = world.data
                data.joint(PREFIX + "bag").qvel[1] = -1.0
                data.joint(PREFIX + "dummy_middle_yaw").qvel[0] = 15.0
                world.advance(0.5)
                self.assertGreater(tilt(data.joint(PREFIX + "bag").qpos), 10)
                world.advance(5.5)
                self.assertLess(abs(np.degrees(data.joint(PREFIX + "dummy_middle_yaw").qpos[0])), 2)
                self.assertTrue(np.isfinite(data.qpos).all())
                self.assertEqual(sum(int(w.number) for w in data.warning), 0)


class Bridge(unittest.TestCase):
    def test_the_planks_give_under_a_load_and_the_weight_keeps_swinging(self):
        scene = load_scene(scene_file("bridge"))
        body = load_body(scene.build)
        model, data = body.model, mujoco.MjData(body.model)
        body.command(data, body.default_command(body.measured(data)))
        plank = model.body(PREFIX + "plank_5").id
        weight = data.joint(PREFIX + "weight").qpos
        data.xfrc_applied[plank, 2] = -400.0
        highest = 0.0
        while data.time < 16.0:
            mujoco.mj_step(model, data)
            if data.time > 10.0:
                highest = max(highest, float(np.degrees(weight[0])) + 40)
        self.assertAlmostEqual(highest, 40, delta=1)
        sag = 0.285 - float(data.xpos[plank, 2])
        self.assertTrue(0.01 < sag < 0.08, f"sagged {sag:.3f} m")


def tilt(quat: np.ndarray) -> float:
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(quat[0]))))))


if __name__ == "__main__":
    unittest.main()
