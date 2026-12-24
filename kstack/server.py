"""The MCP server: the agent's tools over HTTP on this machine.

The world runs on the main thread and never waits for the server. A tool call
only reads what the world has recorded, so the server runs on its own thread
and answers at once.
"""

import socket
import threading

import anyio
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .tools import Jpeg, Refused, Reply, Tools

INSTRUCTIONS = (
    "Call instructions() first, before anything else, and follow its rules exactly. You "
    "control a simulated humanoid robot in a world that runs in real time and never pauses. "
    "You move it by writing joint angles over time into a motion file (saving it is acting), "
    "you see by watching: call watch() the moment you have saved. "
    "clock() tells the time, body() describes your body. "
    "Nothing tells you when something goes wrong; you compare and correct."
)

WATCH = (
    "See the present: this moment, with the latest picture. For every joint the angle its motor "
    "is aiming for and the angle it is really at (degrees), touch, balance, and what became of "
    "the last saved motion file. "
    "`camera` is \"head\" (your own eyes, the default) or \"outside\" (a third-person view of "
    "your whole body). `zoom` (1 to 3) zooms the outside camera from its next picture until you "
    "change it; your eyes have no zoom. `fingers` adds the finger joints. `command` is the user's "
    "request, word for word; pass it once for each new request."
)
WATCH_MODE = (
    " This also puts you into watch mode: end your turn, and what you feel and see from here on "
    "reaches you by itself, again and again, until you save the motion file or call watch(on=False)."
)


def _to_content(reply: Reply) -> list:
    return [Image(data=part.data, format="jpeg") if isinstance(part, Jpeg) else part for part in reply]


def build_server(tools: Tools, watch: bool = False) -> MCPServer:
    """`watch` adds watch mode, for a harness that can send its agent what happens."""
    server = MCPServer("robot", instructions=INSTRUCTIONS, log_level="WARNING")

    def answer(label: str, job) -> list:
        try:
            reply = job()
        except Refused as refusal:
            print(f"{label}  refused: {refusal}", flush=True)
            raise ToolError(f"refused: {refusal}") from None
        print(f"{label}  at {tools.world.time:.1f} s", flush=True)
        return reply

    @server.tool(structured_output=False)
    async def instructions(ctx: Context) -> list:
        """READ THIS FIRST, before any other call. The rules for driving the robot, how to
        work, the motion file format and file paths, and how to read the feedback. Short
        and in plain English. Follow it exactly."""
        return answer("instructions()", lambda: [tools.instructions()])

    @server.tool(structured_output=False)
    async def body(ctx: Context) -> list:
        """Your body, as reference: every link (position, axis, mass), every joint (limits,
        speed, torque, default stiffness and damping), the motors, the hands, the touch
        patches and the camera. Read it once, while your first move plays; look things up
        as needed."""
        return answer("body()", lambda: [tools.body()])

    @server.tool(structured_output=False)
    async def clock(ctx: Context) -> list:
        """The current sim time, nothing else. Call it right before you write a row that
        must happen at an exact time; a new motion that starts with a bare @ needs no time."""
        return answer("clock()", lambda: [tools.clock()])

    @server.tool(name="watch", structured_output=False, description=WATCH + (WATCH_MODE if watch else ""))
    async def present(
        ctx: Context,
        on: bool = True,
        camera: str = "head",
        zoom: float | None = None,
        fingers: bool = False,
        command: str = "",
    ) -> list:
        label = f"watch(camera={camera})" if on else "watch(on=False)"
        if zoom is not None:
            label += f" zoom={zoom}"
        if command:
            label += f" {command!r}"
        return _to_content(answer(label, lambda: tools.watch(on, camera, zoom, fingers, command)))

    return server


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def start_in_background(server: MCPServer, host: str, port: int) -> threading.Thread:
    def serve():
        anyio.run(lambda: server.run_streamable_http_async(host=host, port=port))

    thread = threading.Thread(target=serve, name="mcp-server", daemon=True)
    thread.start()
    return thread
