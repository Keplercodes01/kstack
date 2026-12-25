"""Start the world and its MCP server, or play a motion file by hand.

    .venv/bin/mjpython -m kstack serve --workspace <agent folder> --scene grab
    .venv/bin/mjpython -m kstack play examples/wave.traj

The world runs in real time from the moment it starts and never pauses.
Stopping `serve` ends the run; starting it again is a fresh start.
Add --headless to either for no viewer window (then plain python works too).
In the viewer, double-click an object to select it, then hold Ctrl and drag
with the right mouse button to pull it.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import motion
from .body import load_body
from .robots import DEFAULT_ROBOT, ROBOTS, pick
from .rollout import Rollout
from .scenes import WORLDS, load_scene, scene_file
from .tools import MOTION_FILE, Tools, fresh_workspace
from .voice import voice
from .world import World, format_moments

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
TICK = 0.001  # seconds the main loop sleeps between catching up with the wall clock
VIEWER_HZ = 60
PLAY_SETTLE_SECONDS = 1.0  # keep running after the last row so the body settles


def serve(
    workspace: Path, rollouts: Path | None, scene_file: Path | None, robot: str, hands: str | None, form: str,
    start: str | None, port: int, headless: bool,
) -> int:
    from .server import build_server, port_is_free, start_in_background

    if not port_is_free(HOST, port):
        print(f"port {port} is already in use; is another world running?", file=sys.stderr)
        return 1

    scene = load_scene(scene_file)
    body = load_body(scene.build, full=form == "full", robot=robot, hands=hands, start=scene.start(start))
    workspace = workspace.resolve()
    fresh_workspace(workspace)
    rollout = Rollout(rollouts, scene, body) if rollouts else None
    mouth = voice()
    world = World(body, workspace / MOTION_FILE, scene.bodies, rollout, mouth)
    tools = Tools(world, workspace, rollout)
    start_in_background(build_server(tools), HOST, port)
    print(f"workspace  {workspace}")
    print(f"rollout    {rollout.dir if rollout else 'off'}")
    print(f"scene      {scene_file or 'empty floor'}")
    print(f"robot      {body.robot.label}, {body.hand.label}")
    print(f"body       {form} ({len(body.joints)} joints)")
    print(f"agents connect to  http://{HOST}:{port}/mcp", flush=True)
    try:
        _run(world, headless, until=None)
    except KeyboardInterrupt:
        pass
    finally:
        if mouth:
            mouth.stop()
        if rollout:
            rollout.close()
    return 0


def _run(world: World, headless: bool, until: float | None) -> None:
    """Keep the world in step with the wall clock until `until`, or forever."""

    def going() -> bool:
        return until is None or world.time < until

    if headless:
        if until is None:
            print("running without a viewer; press Ctrl-C to stop", flush=True)
        while going():
            world.keep_up()
            time.sleep(TICK)
        return

    import mujoco.viewer

    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        _keep_it_light(viewer)
        world.viewer = viewer
        next_sync = 0.0
        while viewer.is_running() and going():
            world.keep_up()
            if time.perf_counter() >= next_sync:
                viewer.sync()
                next_sync = time.perf_counter() + 1 / VIEWER_HZ
            time.sleep(TICK)
        if until is not None:
            print("motion finished; close the viewer window to exit", flush=True)
            while viewer.is_running():
                viewer.sync()
                time.sleep(1 / VIEWER_HZ)


def _keep_it_light(viewer) -> None:
    """The viewer is for watching experiments, so it skips shadows, reflections,
    the sky and haze: about half the drawing work. The agent's camera keeps them."""
    import mujoco

    with viewer.lock():
        for flag in (
            mujoco.mjtRndFlag.mjRND_SHADOW,
            mujoco.mjtRndFlag.mjRND_REFLECTION,
            mujoco.mjtRndFlag.mjRND_SKYBOX,
            mujoco.mjtRndFlag.mjRND_HAZE,
        ):
            viewer.user_scn.flags[flag] = False


def play(motion_file: Path, scene_file: Path | None, robot: str, hands: str | None, form: str, start: str | None, headless: bool) -> int:
    """Play a motion file from the start in real time, printing what the body did."""
    scene = load_scene(scene_file)
    body = load_body(scene.build, full=form == "full", robot=robot, hands=hands, start=scene.start(start))
    try:
        rows = motion.parse(motion_file.read_text(), [c.name for c in body.channels])
        motion.plan(rows, body.channels, 0.0, body.default_command(np.zeros(len(body.joints))))
    except motion.MotionError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    end = (rows[-1].time if rows else 0.0) + PLAY_SETTLE_SECONDS
    world = World(body, motion_file, scene.bodies, voice=None if headless else voice(), keep=end + 1)  # it is all printed at the end
    if headless:
        world.advance(end)
    else:
        _run(world, headless=False, until=end)
    view = world.view(-1.0)
    print(format_moments(body.names, view.moments, body.touch_names), flush=True)
    return 0


def add_robot_arguments(parser: argparse.ArgumentParser) -> None:
    """--robot, --hands, --body and --start, the same everywhere."""
    offered = "; ".join(f"{name}: {', '.join(robot.hands)}" for name, robot in ROBOTS.items())
    parser.add_argument("--robot", choices=ROBOTS, default=DEFAULT_ROBOT, help=f"which robot (default: {DEFAULT_ROBOT})")
    parser.add_argument("--hands", help=f"its hands, the first by default. {offered}")
    parser.add_argument(
        "--body",
        choices=["upper", "full"],
        default="upper",
        help="upper: pinned pelvis, waist, neck, arms and hands (default). full: the whole humanoid, free-standing",
    )
    parser.add_argument("--start", help="where in the scene it starts, by name; the scene's first place by default")


def main() -> int:
    parser = argparse.ArgumentParser(prog="kstack")
    commands = parser.add_subparsers(dest="command", required=True)

    serve_parser = commands.add_parser("serve", help="start the world and its MCP server")
    serve_parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="the agent's folder: motion.traj is read from it",
    )
    serve_parser.add_argument(
        "--scene", type=scene_file, help=f"a world that comes with kstack ({', '.join(WORLDS)}) or an MJCF file; without one, an empty floor"
    )
    add_robot_arguments(serve_parser)
    serve_parser.add_argument(
        "--rollouts",
        type=Path,
        help="record the run into a new folder here (off without it); nothing is ever deleted",
    )
    serve_parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve_parser.add_argument("--headless", action="store_true", help="no viewer window")

    play_parser = commands.add_parser("play", help="play a motion file from the start, in real time")
    play_parser.add_argument("motion_file", type=Path)
    play_parser.add_argument("--scene", type=scene_file, help="as for serve")
    add_robot_arguments(play_parser)
    play_parser.add_argument("--headless", action="store_true", help="no viewer window; runs as fast as it can")

    args = parser.parse_args()
    try:
        pick(args.robot, args.hands)
        load_scene(args.scene).start(args.start)
    except ValueError as error:
        parser.error(str(error))
    if args.command == "serve":
        return serve(
            args.workspace, args.rollouts, args.scene, args.robot, args.hands, args.body, args.start, args.port, args.headless
        )
    return play(args.motion_file, args.scene, args.robot, args.hands, args.body, args.start, args.headless)


if __name__ == "__main__":
    sys.exit(main())
