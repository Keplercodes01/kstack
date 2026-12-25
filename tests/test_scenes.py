"""The worlds that come with kstack, with every robot.

Run with: .venv/bin/python -m unittest discover tests"""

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
NEVER_STILL = ("sushi",)  # its objects ride a turntable


class Worlds(unittest.TestCase):
    def test_each_is_found_by_name_and_every_file_is_listed(self):
        self.assertEqual({path.stem for path in (DATA / "scenes").glob("*.xml")}, set(WORLDS))
        for name in WORLDS:
            self.assertEqual(load_scene(scene_file(name)).name, name)
        self.assertEqual(scene_file("my/own.xml"), Path("my/own.xml"))

    def test_each_settles_and_every_robot_stands_in_it_untouched(self):
        for name in WORLDS:
            scene = load_scene(scene_file(name))
            for robot in ROBOTS:
                with self.subTest(world=name, robot=robot):
                    body = load_body(scene.build, full=True, robot=robot)
                    world = World(body, Path("/nonexistent/motion.traj"), scene.bodies)
                    start = world.object_poses().reshape(-1, 7)[:, :3]
                    world.advance(3.0)
                    moved = np.linalg.norm(world.object_poses().reshape(-1, 7)[:, :3] - start, axis=1)
                    if name not in NEVER_STILL:
                        self.assertLess(max(moved, default=0.0), 0.005, "everything should rest where it was placed")
                    self.assertGreater(body.base(world.data)[3], body.height - 0.03, "the robot should still be standing")
                    touched = {n for n, v in zip(body.touch_names, body.touch(world.data)) if v > 0}
                    self.assertEqual({n for n in touched if not n.endswith(STANDS_CLEAR)}, set())


class Grab(unittest.TestCase):
    def test_every_hand_reaches_every_object_without_a_step(self):
        scene = load_scene(scene_file("grab"))
        for robot, about in ROBOTS.items():
            for hands in about.hands:
                body = load_body(scene.build, full=False, robot=robot, hands=hands)
                for name in scene.objects:
                    with self.subTest(robot=robot, hands=hands, object=name):
                        self.assertTrue(touches(self, body, scene.bodies, PREFIX + name))


def touches(test: unittest.TestCase, body: Body, objects: tuple[str, ...], name: str) -> bool:
    """Reach over the object, then down onto it, with the hand on its side."""
    with tempfile.TemporaryDirectory() as folder:
        world = World(body, Path(folder) / "motion.traj", objects)
        model, data = world.model, world.data
        thing = model.body(name).id
        at = data.xpos[thing].copy()
        side = "left" if at[1] > 0 else "right"
        skin = {i for patch in body.touch_patches if patch.name.startswith(f"touch_{side}") for i in patch.bodies}
        over = reach(body, side, at + [0, 0, 0.16])
        down = reach(body, side, at, over)
        out = reach(body, side, np.array([0.30, np.sign(at[1]) * 0.30, 1.05]))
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


def reach(body: Body, side: str, goal: np.ndarray, start: dict[str, float] | None = None) -> dict[str, float]:
    """Joint angles that bring the end of a hand near `goal`, by damped least squares."""
    model, data = body.model, mujoco.MjData(body.model)
    names = ("waist_yaw", "waist_pitch", f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")
    joints = [j for j in body.joints if j.name.startswith(names)]
    adr = [j.qpos_adr for j in joints]
    dofs = [int(model.jnt_dofadr[model.actuator_trnid[j.actuator, 0]]) for j in joints]
    low, high = (np.radians([getattr(j, end) for j in joints]) * 0.97 for end in ("lower", "upper"))
    palm = model.body(body.anatomy.parts[f"{side}_palm"]).id
    mujoco.mj_kinematics(model, data)
    ahead = data.xpos[palm] + [0.12, 0.0, 0.0]  # at the start every hand points forward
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


class Machine(unittest.TestCase):
    """It rings the bell once both faults are repaired, and not before."""

    def rings(self, ramp: bool, domino: bool, push: bool = True) -> bool:
        scene = load_scene(scene_file("machine"))
        body = load_body(scene.build)
        model, data = body.model, mujoco.MjData(body.model)
        if ramp:
            data.joint(PREFIX + "lower_ramp").qpos[0] = np.radians(-18)
        if domino:
            at = model.jnt_qposadr[model.body(PREFIX + "domino_4").jntadr[0]]
            data.qpos[at : at + 2] = model.site(PREFIX + "domino_mark").pos[:2]
        body.command(data, body.default_command(body.measured(data)))
        if push:
            data.qvel[model.body(PREFIX + "ball").dofadr[0] + 1] = -0.35
        swing = 0.0
        while data.time < 5.0:
            mujoco.mj_step(model, data)
            swing = max(swing, abs(float(data.joint(PREFIX + "bell").qpos[0])))
        return swing > np.radians(8)

    def test_it_runs_only_when_repaired_and_set_off(self):
        self.assertTrue(self.rings(ramp=True, domino=True))
        self.assertFalse(self.rings(ramp=False, domino=True))
        self.assertFalse(self.rings(ramp=True, domino=False))
        self.assertFalse(self.rings(ramp=True, domino=True, push=False))

    def test_every_hand_reaches_what_needs_repairing_and_the_ball(self):
        scene = load_scene(scene_file("machine"))
        for robot, about in ROBOTS.items():
            for hands in about.hands:
                body = load_body(scene.build, robot=robot, hands=hands)
                for name in ("domino_4", "ball"):
                    with self.subTest(robot=robot, hands=hands, object=name):
                        self.assertTrue(touches(self, body, scene.bodies, PREFIX + name))


class Sushi(unittest.TestCase):
    def test_the_turntable_turns_by_itself_and_carries_everything_along(self):
        scene = load_scene(scene_file("sushi"))
        body = load_body(scene.build)
        self.assertEqual(len(body.joints), len(load_body().joints), "its motor is not one of the robot's")
        self.assertNotIn("turntable", body_spec(body))
        world = World(body, Path("/nonexistent/motion.traj"), scene.bodies)
        centre = body.model.site(PREFIX + "turntable").pos[:2]
        riders = [i for i, name in enumerate(scene.objects) if name != "own_plate"]

        def polar():
            x, y = (world.object_poses().reshape(-1, 7)[riders, :2] - centre).T
            return np.hypot(x, y), np.arctan2(y, x)

        world.advance(1.0)
        radius, angle = polar()
        world.advance(10.0)
        later, turned = polar()
        self.assertLess(np.abs(later - radius).max(), 0.004)
        np.testing.assert_allclose((turned - angle) % (2 * np.pi), 2.0, atol=0.03)


class Dojo(unittest.TestCase):
    def test_what_is_hit_comes_back_to_rest_and_the_robot_is_left_standing(self):
        scene = load_scene(scene_file("dojo"))
        for robot in ROBOTS:
            with self.subTest(robot=robot):
                body = load_body(scene.build, full=True, robot=robot)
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
