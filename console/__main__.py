"""The console: one world, one agent conversation, watched and prompted from a browser.

    kstack [--scene plain|grab|steps|primary|<scene.xml>] [--model claude-opus-5-6] [--effort low]

It starts the world and opens the page. The world runs from then on and never
pauses. Each request on the page goes to the same agent conversation (Claude
Code, Codex or Antigravity, whichever runs the model picked, with your own login,
launched the way kbench launches it, in its own folder outside the repository),
so the robot and the agent both remember what came before. Stop interrupts the
agent; the world runs on. New world is the only reset. Ctrl-C quits.
`--host 0.0.0.0` lets others on the same network open the page. Installed from GitHub,
it looks for a newer release once the page is open, and the page offers it (update.py).

In watch mode (Claude Code only) the console sends the agent what its body feels and sees,
a glimpse each time its turn ends, until it saves the motion file.

kstack is used as it is: the agent reaches the robot only through the MCP server.
"""

import argparse
import base64
import ipaddress
import json
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from kbench.agents import ClaudeCode, Report, agent_for
from kbench.run import HOST, STOP_GRACE, _empty, _free_port, _stop, _tail, _wait_for
from kstack.__main__ import add_robot_arguments
from kstack.body import load_body
from kstack.robots import ROBOTS, pick
from kstack.scenes import WORLDS, load_scene, scene_file
from kstack.server import build_server, start_in_background
from kstack.tools import MOTION_FILE, Jpeg, Refused, Reply, Tools
from kstack.voice import DEFAULT_VOICE, voice, voices
from kstack.world import World

from .app import APP, make_app
from .update import choose as choose_updates, install, newer, outcome, page_is_open
from .video import Video

PAGE = Path(__file__).with_name("page.html")
PYPROJECT = Path(__file__).parent.parent / "pyproject.toml"


def version() -> str | None:
    """The version running: the installed one, or in a clone the one its pyproject.toml names."""
    try:
        return metadata.version("kstack")
    except metadata.PackageNotFoundError:
        try:
            return tomllib.loads(PYPROJECT.read_text())["project"]["version"]
        except (OSError, KeyError, tomllib.TOMLDecodeError):
            return None
FOLDER = Path.home() / "dev" / "kstack-agents" / "console"  # the agent's folder, emptied for every new world
DEFAULT_PORT = 8700
TICK = 0.001  # seconds the loop sleeps between catching up with the wall clock
WATCH_TICK = 0.02  # seconds between checks for a glimpse to send an agent that is watching
CLOCK_PERIOD = 0.5  # seconds between clock updates to each page
# The models on the page, newest first in each family, by the CLI that runs them; only
# those whose CLI is installed are offered. Fable needs usage credits on some plans.
MODELS = {
    "claude": {
        "claude-opus-5-6": "Opus 5.6", "claude-opus-5-5": "Opus 5.5", "claude-opus-5": "Opus 5",
        "claude-opus-4-8": "Opus 4.8", "claude-opus-4-7": "Opus 4.7", "claude-opus-4-6": "Opus 4.6",
        "claude-sonnet-5-6": "Sonnet 5.6", "claude-sonnet-5-5": "Sonnet 5.5", "claude-sonnet-5": "Sonnet 5", "claude-sonnet-4-6": "Sonnet 4.6",
        "claude-haiku-5-5": "Haiku 5.5", "claude-haiku-4-5": "Haiku 4.5",
        "claude-fable-5-2": "Fable 5.2", "claude-fable-5-1": "Fable 5.1", "claude-fable-5": "Fable 5",
    },
    "codex": {
        "gpt-6.3-astra": "GPT-6.3 Astra", "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.1-terra": "GPT-6.1 Terra",
        "gpt-6-luna": "GPT-6 Luna",
    },
    "agy": {
        "gemini-helium": "Gemini Helium",
        "gemini-4-neon": "Gemini 4 Neon", "gemini-4-carbon": "Gemini 4 Carbon", "gemini-4-hydrogen": "Gemini 4 Hydrogen",
    },
}  # fmt: skip
NAMES = {model: name for family in MODELS.values() for model, name in family.items()}
EFFORTS = ("low", "medium", "high", "xhigh", "max")


FORMS = {"upper": "Upper body", "full": "Full body"}
# What the page's dropdowns offer: each robot with its own hands.
OFFERED = {
    name: {"label": robot.label, "hands": {hand: h.label for hand, h in robot.hands.items()}} for name, robot in ROBOTS.items()
}


def installed() -> dict[str, str]:
    """The models whose agent CLI is on this computer, by id, with their names."""
    return {model: name for cli, family in MODELS.items() if shutil.which(cli) for model, name in family.items()}


class Feed:
    """What the pages show of the current world: its events in order, kept so a page
    opened late sees everything since the world began."""

    def __init__(self):
        self.changed = threading.Condition()
        self.events: list[dict] = []
        self.world = 0  # counts worlds, so a page knows when to start over
        self.clock = lambda: None
        self.status = {"agent": "idle", "queued": 0}
        self.update: dict | None = None  # a newer release to offer: here, latest, and whether it was accepted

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

    def offer(self, update: dict | None) -> None:
        with self.changed:
            self.update = update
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
    or effort means a new Agent resuming the same session. While it watches, each turn it ends
    is answered with a glimpse of what has happened since."""

    def __init__(self, kind: ClaudeCode, url: str, folder: Path, feed: Feed, tools: Tools, resume: str | None = None):
        self.kind, self.feed, self.tools = kind, feed, tools
        self.report = Report(session=resume)
        self.lock = threading.Lock()  # guards `unread`, `busy` and its input
        self.unread = 0  # messages sent that it has not read yet; it reads them between its steps
        self.busy = False  # in the middle of a turn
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
            threading.Thread(target=self._watch, daemon=True),
        ]
        for reader in self.readers:
            reader.start()

    def alive(self) -> bool:
        return self.process.poll() is None

    def ask(self, prompt: str) -> None:
        with self.lock:
            self._tell(prompt)
        self._status()

    def interrupt(self) -> None:
        self.tools.watching = None
        with self.lock:
            self._send({"type": "control_request", "request_id": f"stop-{time.monotonic()}", "request": {"subtype": "interrupt"}})

    def close(self) -> None:
        self.muted = True
        _stop(self.process)
        for reader in self.readers:
            reader.join(timeout=STOP_GRACE)

    def problem(self) -> str:
        return _tail(self.errors)

    @property
    def session(self) -> str | None:
        return self.report.session

    def _tell(self, content: str | list) -> None:
        """Send a message (with the lock held)."""
        self.unread += 1
        self._send({"type": "user", "message": {"role": "user", "content": content}})

    def _watch(self) -> None:
        """While the agent watches, wake it with a glimpse whenever its turn has ended. Never
        in the middle of one: the glimpse would be old by the time it was read."""
        while self.alive() and not self.muted:
            time.sleep(WATCH_TICK)
            if self.tools.watching is None:
                continue
            with self.lock:
                if self.busy or self.unread:
                    continue
                glimpse = self.tools.glimpse()
                if glimpse:
                    self._tell(_message(glimpse))
            if self.tools.watching is None:  # it saved the file and ended its turn without watching again
                self.feed.add({"type": "done"})
                self._status()

    def _status(self) -> None:
        waiting = self.unread if self.busy else max(0, self.unread - 1)
        working = self.busy or self.unread or self.tools.watching
        self.feed.set(agent="working" if working else "idle", queued=waiting)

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
            shown = self.kind.read(event, self.report)
            kind = event.get("type")
            if kind == "system" and event.get("subtype") == "init" and self.report.connected is False:
                self.feed.add({"type": "problem", "text": "The robot's server did not connect to the agent."})
            for each in shown:
                self.feed.add(each)
            if event.get("isReplay"):  # it has read a message
                with self.lock:
                    self.unread, self.busy = max(0, self.unread - 1), True
            elif kind == "result":
                with self.lock:
                    self.busy = False
                if event.get("is_error") and event.get("subtype") != "error_during_execution":
                    self.feed.add({"type": "problem", "text": str(event.get("result") or event.get("subtype"))})
                if self.tools.watching is None:
                    self.feed.add({"type": "done"})
            elif kind == "control_response":
                response = (event.get("response") or {}).get("response") or {}
                self.tools.watching = None  # it may have called watch() just before it stopped
                with self.lock:
                    self.unread = len(response.get("still_queued") or [])
                self.feed.add({"type": "stopped"})
            if kind in ("user", "result", "control_response"):
                self._status()


def _message(reply: Reply) -> list[dict]:
    """A glimpse as the content of a message to Claude Code."""
    return [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(part.data).decode()}}
        if isinstance(part, Jpeg)
        else {"type": "text", "text": part}
        for part in reply
    ]


class TurnAgent:
    """Codex or Antigravity: one run per request, each going on with the same session. Requests
    sent while one runs wait their turn. Going on with another model or effort means a new
    TurnAgent resuming the same session."""

    def __init__(self, kind, url: str, folder: Path, feed: Feed, resume: str | None = None):
        self.kind, self.url, self.folder, self.feed = kind, url, folder, feed
        self.session = resume  # the CLI's session id, once it says
        self.waiting: list[str] = []
        self.process: subprocess.Popen | None = None
        self.report = Report()
        self.muted = False  # once it is being ended, nothing more of it reaches the page
        self.stopped = False  # the request running now was stopped from the page
        self.errors: list[str] = []
        self.lock = threading.Lock()

    def alive(self) -> bool:
        return True  # a run that fails says so on the page; the next request starts another

    def ask(self, prompt: str) -> None:
        with self.lock:
            self.waiting.append(prompt)
            if self.process is None:
                self._next()
            self._status()

    def interrupt(self) -> None:
        with self.lock:
            if self.process and self.process.poll() is None:
                self.stopped = True
                self.process.send_signal(signal.SIGINT)

    def close(self) -> None:
        self.muted = True
        with self.lock:
            self.waiting.clear()
            process = self.process
        if process:
            _stop(process)

    def problem(self) -> str:
        return _tail(self.errors)

    def _next(self) -> None:
        """Start the next waiting request, if any (with the lock held)."""
        self.process = None
        if self.muted or not self.waiting:
            return
        prompt = self.waiting.pop(0)
        self.report, self.errors, self.stopped = Report(session=self.session), [], False
        self.kind.prepare(self.folder, self.url)
        try:
            self.process = subprocess.Popen(
                self.kind.command(prompt, self.url, self.session, keep=True),
                cwd=self.folder,
                env=self.kind.env(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as error:
            self.feed.add({"type": "problem", "text": f"The agent did not start: {error}"})
            self.feed.add({"type": "done"})
            return self._next()
        threading.Thread(target=self._follow, args=(self.process,), daemon=True).start()

    def _follow(self, process: subprocess.Popen) -> None:
        """Read one run's output as it comes and pass it on to the pages; then start the next."""
        said = self.errors  # this run's own
        errors = threading.Thread(target=lambda: said.extend(process.stderr), daemon=True)
        errors.start()
        for line in process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not self.muted:
                for shown in self.kind.read(event, self.report):
                    self.feed.add(shown)
                self.session = self.report.session or self.session
        process.wait()
        errors.join(timeout=STOP_GRACE)
        with self.lock:
            if not self.muted:
                if self.stopped:
                    self.feed.add({"type": "stopped"})
                else:
                    if not self.report.finished:
                        self.feed.add({"type": "problem", "text": self.report.error or "The agent stopped: " + self.problem()})
                    self.feed.add({"type": "done"})
            self._next()
            self._status()

    def _status(self) -> None:
        if not self.muted:
            running = self.process is not None
            self.feed.set(agent="working" if running else "idle", queued=len(self.waiting))


class Console:
    """The world and the agent conversation. Everything here runs on the main thread,
    which owns the world and its renderers; pages ask for things through `commands`."""

    def __init__(self, choice: dict[str, str], folder: Path):
        self.choice, self.folder = choice, folder  # the world, the robot, its hands and its form, by name
        self.feed = Feed()
        self.video = Video()
        self.commands: queue.Queue[tuple] = queue.Queue()
        self.current = Current()
        self.port = _free_port()
        start_in_background(build_server(self.current, watch=True), HOST, self.port)
        _wait_for(self.port)
        self.world: World | None = None
        self.voice = voice()  # the robot's, one for every world
        self.agent: Agent | TurnAgent | None = None
        self.session: str | None = None  # the conversation, kept across agents until a new world
        self.talking = None  # the agent kind whose conversation that is
        self.looking = threading.Lock()  # held while GitHub is asked for a newer release
        self.updating: dict[str, str] | None = None  # the update that was accepted: the world ends for it

    def new_world(self) -> None:
        """A fresh world and, with the next request, a fresh agent: the only reset."""
        self._end_agent()
        self._forget()
        self.current.tools = None
        self.video.close()
        _empty(self.folder)
        robot, hands, form = (self.choice[key] for key in ("robot", "hands", "body"))
        scene = load_scene(scene_file(self.choice["world"]))
        body = load_body(scene.build, full=form == "full", robot=robot, hands=hands)
        if self.voice:
            self.voice.stop()  # the old world's words end with it
        self.world = world = World(body, self.folder / MOTION_FILE, scene.bodies, voice=self.voice)
        self.current.tools = Tools(world, self.folder)
        self.feed.start(lambda: round(world.time, 1))
        self.video.open(world)
        print("new world", flush=True)

    def run(self) -> None:
        self.new_world()
        while not self.updating:
            self._obey()
            self.world.keep_up()
            self.video.keep_up(self.world)
            if self.agent and not self.agent.alive():
                self.feed.add({"type": "problem", "text": "The agent stopped: " + self.agent.problem()})
                self._end_agent()
            time.sleep(TICK)

    def close(self) -> None:
        self._end_agent()
        self._forget()
        if self.voice:
            self.voice.stop()
        self.video.close()

    def _obey(self) -> None:
        while True:
            try:
                command, *args = self.commands.get_nowait()
            except queue.Empty:
                return
            if command == "prompt":
                prompt, kind = args
                self.feed.add({"type": "prompt", "text": prompt, "model": NAMES.get(kind.model, kind.model), "effort": kind.effort})
                if self.agent and self.agent.kind != kind:  # same conversation, another model or effort
                    self._end_agent(running=True)
                if self.talking and self.talking.name != kind.name:  # another CLI: it cannot go on with this one's
                    self._forget()
                    self.feed.add({"type": "problem", "text": "A new conversation: this model runs in another agent, which cannot go on with this one's. The world goes on."})
                if self.agent is None:
                    url = f"http://{HOST}:{self.port}/mcp"
                    tools = self.current.tools
                    tools.live = isinstance(kind, ClaudeCode)  # the others take no message once started
                    if tools.live:
                        self.agent = Agent(kind, url, self.folder, self.feed, tools, resume=self.session)
                    else:
                        self.agent = TurnAgent(kind, url, self.folder, self.feed, resume=self.session)
                    self.talking = kind
                self.agent.ask(prompt)
                print(f"request at {self.world.time:.1f} s ({kind.model}, {kind.effort}): {prompt!r}", flush=True)
            elif command == "stop" and self.agent:
                self.agent.interrupt()
            elif command == "zoom":
                self.video.zoom(args[0])
            elif command == "voice" and self.voice:
                self.voice.name = args[0]
            elif command == "new":
                self.choice = args[0]
                self.new_world()
            elif command == "update" and self.feed.update:
                self.updating = self.feed.update
                self.feed.offer({**self.updating, "accepted": True})
                return
            elif command == "later":
                self.feed.offer(None)

    def _end_agent(self, running: bool = False) -> None:
        """Interrupt the agent and let it exit; with `running`, the world goes on meanwhile."""
        process = self.agent and self.agent.process
        if running and process and process.poll() is None:
            self.agent.muted = True
            process.send_signal(signal.SIGINT)
            deadline = time.monotonic() + STOP_GRACE
            while process.poll() is None and time.monotonic() < deadline:
                self.world.keep_up()
                self.video.keep_up(self.world)
                time.sleep(TICK)
        if self.agent:
            self.agent.close()
            self.session = self.agent.session or self.session
            self.agent = None
            self.current.tools.watching = None
        self.feed.set(agent="idle", queued=0)

    def _forget(self) -> None:
        """Delete the finished conversation, which its agent kept so it could go on."""
        if self.talking:
            self.talking.forget(self.session, self.folder)
        self.session = self.talking = None


def choose(now: dict[str, str], asked: dict, worlds: dict[str, str]) -> dict[str, str] | None:
    """The next world, and the robot, hands and body in it: what was asked for, else as now.
    Another robot comes with its own first hands unless told otherwise. None if there is no such thing."""
    world = asked.get("world", now["world"])
    robot = asked.get("robot", now["robot"])
    hands = asked.get("hands", now["hands"] if robot == now["robot"] else None)
    form = asked.get("body", now["body"])
    if world not in list(worlds) or robot not in list(ROBOTS) or form not in list(FORMS):
        return None
    offered = list(ROBOTS[robot].hands)
    hands = offered[0] if hands is None else hands
    return {"world": world, "robot": robot, "hands": hands, "body": form} if hands in offered else None


def from_our_page(host: str, origin: str | None) -> bool:
    """Whether a request comes from this page, not from another website open in the same browser,
    which could otherwise drive the agent on the user's login. `host` must be an address or this
    computer's own name: a website can point its own name here, but not those. `origin`, which
    browsers send with every POST, must be this page."""
    try:
        name = urlsplit(f"//{host}").hostname or ""
    except ValueError:
        return False
    mine = socket.gethostname().lower()
    if name not in ("localhost", mine, mine.removesuffix(".local") + ".local"):
        try:
            ipaddress.ip_address(name)
        except ValueError:
            return False
    return origin is None or origin == f"http://{host}"


def handler(console: Console, about: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal for the world
            pass

        def do_GET(self):
            if not self._ours():
                return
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
            if not self._ours():
                return
            path = self.path.split("?")[0]
            if path == "/prompt":
                asked = self._asked()
                prompt = str(asked.get("prompt", "")).strip()
                model, effort = asked.get("model", about["model"]), asked.get("effort", about["effort"])
                if not prompt or model not in about["models"] or effort not in EFFORTS:
                    return self._send(400, "text/plain", b"empty request, or an unknown model or effort")
                console.commands.put(("prompt", prompt, agent_for(model, effort)))
            elif path == "/stop":
                console.commands.put(("stop",))
            elif path == "/zoom":
                by = self._asked().get("by")
                if by not in (1, -1):
                    return self._send(400, "text/plain", b"zoom by 1 or -1")
                console.commands.put(("zoom", by))
            elif path == "/voice":
                name = self._asked().get("voice")
                if name is not None and name not in about["voices"]:
                    return self._send(400, "text/plain", b"no such voice on this computer")
                about["voice"] = name
                console.commands.put(("voice", name))
            elif path == "/new":
                choice = choose(about["choice"], self._asked(), about["worlds"])
                if choice is None:
                    return self._send(400, "text/plain", b"unknown world, robot, hands or body")
                about["choice"] = choice  # what the page shows with the new world
                about["updated"] = None  # said once, with the first world
                console.commands.put(("new", choice))
            elif path == "/opened":  # every time the page is opened, look for a newer release
                if self._here():
                    others = {DEFAULT_PORT} - {self.server.server_port}
                    threading.Thread(target=look_for_update, args=(console, others), name="update", daemon=True).start()
            elif path in ("/update", "/later"):  # the answer to the offer
                if not self._here():
                    return self._send(403, "text/plain", b"only on the computer kstack runs on")
                console.commands.put((path[1:],))
            else:
                return self._send(404, "text/plain", b"not found")
            self._send(202, "text/plain", b"ok")

        def _ours(self) -> bool:
            """Refuse, and say False, if the request comes from another website."""
            ours = from_our_page(self.headers.get("Host", ""), self.headers.get("Origin"))
            if not ours:
                self._send(403, "text/plain", b"only from kstack's own page, opened by address or this computer's name")
            return ours

        def _here(self) -> bool:
            """Whether the page is open on this computer, not elsewhere on the network."""
            return self.client_address[0] == "127.0.0.1"

        def _asked(self) -> dict:
            try:
                asked = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return {}
            return asked if isinstance(asked, dict) else {}

        def _send(self, code: int, kind: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Frame-Options", "DENY")  # no other website can show the page inside its own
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
            world, seen, here = None, 0, self._here()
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
                        out.append({"type": "clock", "t": feed.clock(), **feed.status, "update": feed.update if here else None})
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


def look_for_update(console: Console, others: set[int]) -> None:
    """Ask GitHub for a newer release and offer it on the page."""
    if not console.looking.acquire(blocking=False):
        return  # another page has just asked: its answer shows on this one too
    try:
        found = newer(others)
    finally:
        console.looking.release()
    if found and not console.updating:
        print(f"kstack {found['latest']} is out, this is {found['here']}: the page asks whether to update", flush=True)
        console.feed.offer(found)


def main() -> int:
    parser = argparse.ArgumentParser(prog="kstack")
    parser.add_argument("--scene", default="primary", help=f"the first world: {', '.join(WORLDS)} or an MJCF file; the page can change it")
    add_robot_arguments(parser)  # the first world's; the page can change them
    parser.add_argument("--model", choices=sorted(NAMES), help="the page's first choice (default: the newest one installed)")
    parser.add_argument("--effort", choices=EFFORTS, default="low", help="the page's first choice")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets others on the network open the page")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-open", action="store_true", help="don't open the page in the browser")
    parser.add_argument("--auto-update", choices=("on", "off"), help="offer new releases on the page, from now on (default: on)")
    args = parser.parse_args()
    try:
        pick(args.robot, args.hands)
    except ValueError as error:
        parser.error(str(error))
    if not scene_file(args.scene).is_file():
        parser.error(f"no world called {args.scene}, and no such file")
    worlds = WORLDS if args.scene in WORLDS else WORLDS | {args.scene: Path(args.scene).stem}
    choice = choose({"world": args.scene, "robot": args.robot, "hands": args.hands, "body": args.body}, {}, worlds)
    # Ctrl-C quits, even when started from a shell that ignores it, and the agent's own
    # interrupt (on Stop or a switch) reaches it: a child inherits an ignored signal.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    if args.auto_update:
        choose_updates(args.auto_update == "on")
    updated = outcome()
    models = installed()
    if not models:
        parser.error("no agent CLI found: install Claude Code (claude), Codex (codex) or Antigravity (agy)")
    if args.model and args.model not in models:
        parser.error(f"{args.model} runs in an agent CLI that is not installed")

    console = Console(choice, FOLDER)
    about = {
        "choice": choice, "worlds": worlds, "model": args.model or next(iter(models)),
        "effort": args.effort, "models": models, "efforts": EFFORTS, "robots": OFFERED, "bodies": FORMS,
        "updated": updated, "version": version(),
    }  # fmt: skip
    about["voices"] = voices()  # the robot's, chosen on the page; None is silent
    about["voice"] = DEFAULT_VOICE if DEFAULT_VOICE in about["voices"] else next(iter(about["voices"]), None)
    if console.voice:
        console.voice.name = about["voice"]
    server = ThreadingHTTPServer((args.host, args.port), handler(console, about))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="page", daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"kstack  {url}   (Ctrl-C to quit)", flush=True)
    if make_app(DEFAULT_PORT):
        print(f"made {APP}: from now on you can open kstack like any app, from Launchpad, Spotlight or the Dock", flush=True)
    if not page_is_open() and not args.no_open:  # after an update, its tab becomes the console
        webbrowser.open(url)
    try:
        console.run()
    except KeyboardInterrupt:
        pass
    finally:
        console.close()
        server.shutdown()
        server.server_close()
    if console.updating:
        try:
            install(**console.updating, port=args.port)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
