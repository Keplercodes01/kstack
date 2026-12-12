"""The console: one world, one agent conversation, watched and prompted from a browser.

    .venv/bin/python -m console [--scene scenes/primary.xml] [--model claude-opus-5-5] [--effort low]

It starts the world and opens the page. The world runs from then on and never
pauses. Each request on the page goes to the same agent conversation (Claude
Code, with your own login, launched the way kbench launches it, in its own folder
outside the repository), so the robot and the agent both remember what came
before. Stop interrupts the agent; the world runs on. New world is the only reset.
Ctrl-C quits. `--host 0.0.0.0` lets others on the same network open the page.

kstack is used as it is: the agent reaches the robot only through the MCP server.
"""

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kbench.agents import ClaudeCode, Report
from kbench.run import HOST, STOP_GRACE, _empty, _free_port, _stop, _tail, _wait_for
from kstack.body import load_body
from kstack.scenes import load_scene
from kstack.server import build_server, start_in_background
from kstack.tools import MOTION_FILE, Refused, Tools
from kstack.world import World

from .video import Video

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).with_name("page.html")
FOLDER = Path.home() / "dev" / "kstack-agents" / "console"  # the agent's folder, emptied for every new world
DEFAULT_PORT = 8700
TICK = 0.001  # seconds the loop sleeps between catching up with the wall clock
CLOCK_PERIOD = 0.5  # seconds between clock updates to each page
# Claude Code's models, newest first in each family. Fable needs usage credits on some plans.
MODELS = {
    "claude-opus-5-5": "Opus 5.5", "claude-opus-5": "Opus 5", "claude-opus-4-8": "Opus 4.8",
    "claude-opus-4-7": "Opus 4.7", "claude-opus-4-6": "Opus 4.6",
    "claude-sonnet-5-5": "Sonnet 5.5", "claude-sonnet-5": "Sonnet 5", "claude-sonnet-4-6": "Sonnet 4.6",
    "claude-haiku-5-5": "Haiku 5.5", "claude-haiku-4-5": "Haiku 4.5",
    "claude-fable-5-2": "Fable 5.2", "claude-fable-5-1": "Fable 5.1", "claude-fable-5": "Fable 5",
}  # fmt: skip
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class Feed:
    """What the pages show of the current world: its events in order, kept so a page
    opened late sees everything since the world began."""

    def __init__(self):
        self.changed = threading.Condition()
        self.events: list[dict] = []
        self.world = 0  # counts worlds, so a page knows when to start over
        self.clock = lambda: None
        self.status = {"agent": "idle", "queued": 0}

    def start(self, clock) -> None:
        with self.changed:
            self.events, self.world, self.clock = [], self.world + 1, clock
            self.status = {"agent": "idle", "queued": 0}
            self.changed.notify_all()

    def add(self, event: dict) -> None:
        with self.changed:
            event.setdefault("t", self.clock())
            self.events.append(event)
            self.changed.notify_all()

    def set(self, **status) -> None:
        with self.changed:
            self.status = {**self.status, **status}
            self.changed.notify_all()


class Current:
    """The tools of the world going now, for the one MCP server that outlives the worlds."""

    tools: Tools | None = None

    def __getattr__(self, name):
        if self.tools is None:
            raise Refused("the world is being rebuilt")
        return getattr(self.tools, name)


class Agent:
    """Claude Code kept running, its requests sent on its input. Going on with another model
    or effort means a new Agent resuming the same session."""

    def __init__(self, kind: ClaudeCode, url: str, folder: Path, feed: Feed, resume: str | None = None):
        self.kind, self.feed = kind, feed
        self.report = Report()
        self.session = resume  # Claude Code's session id, once it says
        self.pending = 0  # requests sent and not yet answered
        self.muted = False  # once it is being ended, nothing more of it reaches the page
        self.errors: list[str] = []
        self.process = subprocess.Popen(
            kind.command(None, url, resume),
            cwd=folder,
            env=kind.env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.readers = [
            threading.Thread(target=self._follow, daemon=True),
            threading.Thread(target=lambda: self.errors.extend(self.process.stderr), daemon=True),
        ]
        for reader in self.readers:
            reader.start()

    def alive(self) -> bool:
        return self.process.poll() is None

    def ask(self, prompt: str) -> None:
        self.pending += 1
        self._send({"type": "user", "message": {"role": "user", "content": prompt}})
        self.feed.set(agent="working", queued=self.pending - 1)

    def interrupt(self) -> None:
        self._send({"type": "control_request", "request_id": f"stop-{time.monotonic()}", "request": {"subtype": "interrupt"}})

    def close(self) -> None:
        self.muted = True
        _stop(self.process)
        for reader in self.readers:
            reader.join(timeout=STOP_GRACE)

    def problem(self) -> str:
        return _tail(self.errors)

    def _send(self, message: dict) -> None:
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass  # it has ended; the main loop notices and says so

    def _follow(self) -> None:
        """Read the agent's output as it comes and pass it on to the pages."""
        for line in self.process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if self.muted:
                continue
            self.kind.read(event, self.report)
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init":
                self.session = event.get("session_id") or self.session
                if self.report.connected is False:
                    self.feed.add({"type": "problem", "text": "The robot's server did not connect to the agent."})
            for shown in translate(event):
                self.feed.add(shown)
            if kind == "result":
                self.pending = max(0, self.pending - 1)
                if event.get("is_error") and event.get("subtype") != "error_during_execution":
                    self.feed.add({"type": "problem", "text": str(event.get("result") or event.get("subtype"))})
                self.feed.add({"type": "done"})
            elif kind == "control_response":
                response = (event.get("response") or {}).get("response") or {}
                self.pending = len(response.get("still_queued") or [])
                self.feed.add({"type": "stopped"})
            self.feed.set(agent="working" if self.pending else "idle", queued=max(0, self.pending - 1))


class Console:
    """The world and the agent conversation. Everything here runs on the main thread,
    which owns the world and its renderers; pages ask for things through `commands`."""

    def __init__(self, scene_file: Path, full: bool, folder: Path):
        self.full, self.folder = full, folder
        self.scene = load_scene(scene_file)
        self.feed = Feed()
        self.video = Video()
        self.commands: queue.Queue[tuple] = queue.Queue()
        self.current = Current()
        self.port = _free_port()
        start_in_background(build_server(self.current), HOST, self.port)
        _wait_for(self.port)
        self.world: World | None = None
        self.agent: Agent | None = None
        self.session: str | None = None  # the conversation, kept across agents until a new world

    def new_world(self) -> None:
        """A fresh world and, with the next request, a fresh agent: the only reset."""
        self._end_agent()
        _forget(self.session)
        self.session = None
        self.current.tools = None
        self.video.close()
        _empty(self.folder)
        body = load_body(self.scene.build, full=self.full)
        self.world = world = World(body, self.folder / MOTION_FILE, self.scene.bodies)
        self.current.tools = Tools(world, self.folder)
        self.feed.start(lambda: round(world.time, 1))
        self.video.open(world)
        print("new world", flush=True)

    def run(self) -> None:
        self.new_world()
        while True:
            self._obey()
            self.world.keep_up()
            self.video.keep_up(self.world)
            if self.agent and not self.agent.alive():
                self.feed.add({"type": "problem", "text": "The agent stopped: " + self.agent.problem()})
                self._end_agent()
            time.sleep(TICK)

    def close(self) -> None:
        self._end_agent()
        _forget(self.session)
        self.video.close()

    def _obey(self) -> None:
        while True:
            try:
                command, *args = self.commands.get_nowait()
            except queue.Empty:
                return
            if command == "prompt":
                prompt, kind = args
                self.feed.add({"type": "prompt", "text": prompt, "model": MODELS.get(kind.model, kind.model), "effort": kind.effort})
                if self.agent and self.agent.kind != kind:  # same conversation, another model or effort
                    self._end_agent(running=True)
                if self.agent is None:
                    url = f"http://{HOST}:{self.port}/mcp"
                    self.agent = Agent(kind, url, self.folder, self.feed, resume=self.session)
                self.agent.ask(prompt)
                print(f"request at {self.world.time:.1f} s ({kind.model}, {kind.effort}): {prompt!r}", flush=True)
            elif command == "stop" and self.agent:
                self.agent.interrupt()
            elif command == "new":
                self.new_world()

    def _end_agent(self, running: bool = False) -> None:
        """Interrupt the agent and let it exit; with `running`, the world goes on meanwhile."""
        if self.agent and running:
            self.agent.muted = True
            self.agent.process.send_signal(signal.SIGINT)
            deadline = time.monotonic() + STOP_GRACE
            while self.agent.alive() and time.monotonic() < deadline:
                self.world.keep_up()
                self.video.keep_up(self.world)
                time.sleep(TICK)
        if self.agent:
            self.agent.close()
            self.session = self.agent.session or self.session
            self.agent = None
        self.feed.set(agent="idle", queued=0)


def _forget(session: str | None) -> None:
    """Delete a finished conversation's transcript, which Claude Code keeps so it can resume."""
    if not session:
        return
    config = Path(os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    for path in (config / "projects").glob(f"*/{session}.jsonl"):
        path.unlink(missing_ok=True)


def translate(event: dict) -> list[dict]:
    """The parts of one stream-json event of Claude Code that the page shows."""
    kind = event.get("type")
    message = event.get("message") or {}
    content = message.get("content")
    out = []
    if kind == "assistant":
        for block in content or []:
            if block.get("type") == "text" and block.get("text", "").strip():
                out.append({"type": "text", "text": block["text"]})
            elif block.get("type") == "thinking" and block.get("thinking", "").strip():
                out.append({"type": "thinking", "text": block["thinking"]})
            elif block.get("type") == "tool_use":
                name = block.get("name", "").removeprefix("mcp__robot__")
                out.append({"type": "tool", "id": block.get("id"), "name": name, "input": block.get("input") or {}})
    elif kind == "user" and isinstance(content, list):
        for block in content:
            if block.get("type") != "tool_result":
                continue
            parts = block.get("content")
            parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts or []
            texts = [part.get("text", "") for part in parts if part.get("type") == "text"]
            images = [
                part["source"]["data"]
                for part in parts
                if part.get("type") == "image" and (part.get("source") or {}).get("type") == "base64"
            ]
            out.append(
                {
                    "type": "result",
                    "id": block.get("tool_use_id"),
                    "text": "\n".join(texts),
                    "images": images,
                    "error": bool(block.get("is_error")),
                }
            )
    return out


def handler(console: Console, about: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal for the world
            pass

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif path == "/events":
                self._events()
            elif path == "/video":
                self._video()
            else:
                self._send(404, "text/plain", b"not found")

        def do_POST(self):
            path = self.path.split("?")[0]
            if path == "/prompt":
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    asked = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    asked = {}
                prompt = str(asked.get("prompt", "")).strip()
                model, effort = asked.get("model", about["model"]), asked.get("effort", about["effort"])
                if not prompt or model not in MODELS or effort not in EFFORTS:
                    return self._send(400, "text/plain", b"empty request, or an unknown model or effort")
                console.commands.put(("prompt", prompt, ClaudeCode(model, effort)))
            elif path in ("/stop", "/new"):
                console.commands.put((path[1:],))
            else:
                return self._send(404, "text/plain", b"not found")
            self._send(202, "text/plain", b"ok")

        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _events(self) -> None:
            """Server-sent events: the world so far, then each event as it comes, and the clock."""
            feed = console.feed
            self._stream("text/event-stream")
            world, seen = None, 0
            try:
                while True:
                    with feed.changed:
                        feed.changed.wait_for(lambda: feed.world != world or len(feed.events) > seen, CLOCK_PERIOD)
                        out = []
                        if feed.world != world:
                            world, seen = feed.world, 0
                            out.append({"type": "world", **about})
                        out += feed.events[seen:]
                        seen = len(feed.events)
                        out.append({"type": "clock", "t": feed.clock(), **feed.status})
                    self.wfile.write("".join(f"data: {json.dumps(event)}\n\n" for event in out).encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _video(self) -> None:
            """The follow camera as motion JPEG: an <img> plays it as it comes."""
            self._stream("multipart/x-mixed-replace; boundary=frame")
            last = None
            console.video.watch(+1)
            try:
                while True:
                    frame = console.video.next(last)
                    if frame is None:
                        continue
                    last = frame
                    head = f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(frame)}\r\n\r\n"
                    self.wfile.write(head.encode() + frame + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                console.video.watch(-1)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(prog="console")
    parser.add_argument("--scene", type=Path, default=ROOT / "scenes" / "primary.xml")
    parser.add_argument("--body", choices=["full", "upper"], default="full")
    parser.add_argument("--model", choices=sorted(MODELS), default="claude-opus-5-5", help="the page's first choice")
    parser.add_argument("--effort", choices=EFFORTS, default="low", help="the page's first choice")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets others on the network open the page")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-open", action="store_true", help="don't open the page in the browser")
    args = parser.parse_args()
    # Ctrl-C quits, even when started from a shell that ignores it, and the agent's own
    # interrupt (on Stop or a switch) reaches it: a child inherits an ignored signal.
    signal.signal(signal.SIGINT, signal.default_int_handler)

    console = Console(args.scene, args.body == "full", FOLDER)
    about = {
        "scene": console.scene.name, "body": args.body, "model": args.model, "effort": args.effort,
        "models": MODELS, "efforts": EFFORTS,
    }  # fmt: skip
    server = ThreadingHTTPServer((args.host, args.port), handler(console, about))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="page", daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"console  {url}   (Ctrl-C to quit)", flush=True)
    if not args.no_open:
        webbrowser.open(url)
    try:
        console.run()
    except KeyboardInterrupt:
        pass
    finally:
        console.close()
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
