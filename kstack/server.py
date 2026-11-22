"""The MCP server: the agent's four tools over HTTP on this machine.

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
    "you see with look (through your own eyes, or from outside if you choose), body() describes "
    "your body, and where is forward kinematics. "
    "Nothing tells you when something goes wrong; you compare and correct."
)

LOOK = (
    "Return what happened after sim time `since`, as it is now: for every 0.1 s the angle "
    "each joint's motor was aiming for and the angle it really reached (degrees), touch, "
    "notes on saved motion files, and up to 6 frames from the camera you choose: "
    "`camera=\"head\"` (your own eyes, the default) or `camera=\"outside\"` (a third-person "
    "view of your whole body). Without `since`, only the current moment and the latest frame. Returns at once; the world keeps running. "
    "`command` is the user's request you are working on, word for word; pass it on your "
    "first look for each new request. `fingers` adds the finger joints to this reply."
)


WHERE = (
    "Forward kinematics. Give joint angles in degrees, e.g. {\"right_elbow\": 40}; joints left out "
    "are where they were last measured, and no angles means the body as it is now. Returns where "
    "the head camera (and the direction it looks), elbows, wrists, palms (with their axes), "
    "fingertips and feet would be, in metres in the pelvis frame (x forward, y left, z up). "
    "Nothing moves. It knows only your body, never where anything else is."
)


def _to_content(reply: Reply) -> list:
    return [Image(data=part.data, format="jpeg") if isinstance(part, Jpeg) else part for part in reply]


def build_server(tools: Tools) -> MCPServer:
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
        patches and the camera. Read it once before you plan; look things up as needed."""
        return answer("body()", lambda: [tools.body()])

    @server.tool(structured_output=False, description=LOOK)
    async def look(
        ctx: Context, since: float | None = None, command: str = "", fingers: bool = False, camera: str = "head"
    ) -> list:
        label = "look()" if since is None else f"look(since={since:g})"
        if camera != "head":
            label += f" camera={camera}"
        if command:
            label += f" {command!r}"
        return _to_content(answer(label, lambda: tools.look(since, command, fingers, camera)))

    @server.tool(structured_output=False, description=WHERE)
    async def where(ctx: Context, angles: dict[str, float] | None = None) -> list:
        label = f"where({len(angles)} angles)" if angles else "where()"
        return answer(label, lambda: tools.where(angles))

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
