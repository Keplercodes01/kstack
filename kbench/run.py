"""One trial: a fresh world, one agent, one task, judged at the end.

The world is built here the way `kstack serve --headless` builds it, so kbench
can read the sim's true state; the agent sees it only through the MCP server,
like any other run. A fresh world per trial is the same as restarting serve;
nothing resets during a trial. It ends once the agent has finished and its plan
has played out, or at the task's time limit.
"""

import json
import shutil
import signal
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from kstack.body import load_body
from kstack.scenes import load_scene
from kstack.server import build_server, port_is_free, start_in_background
from kstack.tools import MOTION_FILE, Tools
from kstack.world import World

from . import ROOT
from .agents import Report
from .tasks import SCENE, Task, fallen

HOST = "127.0.0.1"
FIRST_PORT = 8766  # kstack serve takes 8765
FOLDER = Path.home() / "dev" / "kstack-agents" / "kbench"  # the agent's folder, emptied for every trial
CHECK_PERIOD = 0.1  # sim seconds between checks of the task, the floor and the agent
SETTLE = 3.0  # sim seconds the world runs on once the agent is done and its plan has played out
MAX_SLIP = 1.0  # seconds the sim may fall behind the wall clock before the trial is void
TICK = 0.001  # seconds the loop sleeps between catching up with the wall clock
STOP_GRACE = 5.0  # seconds a stopped agent gets to exit before it is killed
SAID_CHARS = 300  # how much of each message the live log shows


def run_trial(task: Task, agent, folder: Path = FOLDER, transcript: Path | None = None, limit: float | None = None) -> dict:
    """Run `task` once with `agent` and return the trial's record."""
    limit = task.limit if limit is None else limit
    prompt = request(task, limit)
    started = datetime.now()
    _empty(folder)
    scene = load_scene(SCENE)
    world = World(load_body(scene.build, full=True), folder / MOTION_FILE, scene.bodies)
    port = _free_port()
    start_in_background(build_server(Tools(world, folder)), HOST, port)
    _wait_for(port)

    report = Report()
    url = f"http://{HOST}:{port}/mcp"
    agent.prepare(folder, url)
    process = subprocess.Popen(
        agent.command(prompt, url),
        cwd=folder,
        env=agent.env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    errors: list[str] = []
    readers = [
        threading.Thread(target=_follow, args=(process.stdout, agent, report, transcript), daemon=True),
        threading.Thread(target=lambda: errors.extend(process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()

    passed_at = fell_at = quiet = None
    next_check = 0.0
    wall_start = time.perf_counter()
    while True:
        world.keep_up()
        now = world.time
        if now < next_check:
            time.sleep(TICK)
            continue
        next_check = now + CHECK_PERIOD
        if passed_at is None and task.check(world):
            passed_at = now
        if fell_at is None and fallen(world):
            fell_at = now
        if now >= limit:
            ended = "time limit"
            break
        if process.poll() is not None:  # the agent is done: wait for its plan to play out
            if world.view(None).plan_end is not None:
                quiet = None
            elif quiet is None:
                quiet = now
            elif now - quiet >= SETTLE:
                ended = "agent finished"
                break
    passed = task.check(world)
    slip = time.perf_counter() - wall_start - world.time
    _stop(process)
    for reader in readers:
        reader.join(timeout=STOP_GRACE)
    process.stdout.close()
    process.stderr.close()
    agent.forget(report.session, folder)

    if report.connected is None:
        void = "the agent did not start: " + _tail(errors)
    elif not report.connected:
        void = "the robot's server did not connect"
    elif ended == "agent finished" and not report.finished:
        void = "the agent failed: " + (report.error or _tail(errors))
    elif slip > MAX_SLIP:
        void = f"the sim fell {slip:.1f} s behind the wall clock"
    else:
        void = None
    notes = [note.text for note in world.notes]
    return {
        "started": started.isoformat(timespec="seconds"),
        "task": task.name,
        "agent": agent.name,
        "model": agent.model,
        "effort": agent.effort or "default",
        "kstack": _version(),
        "prompt": prompt,
        "limit_s": limit,
        "status": "void" if void else "passed" if passed else "failed",
        "void": void,
        "ended": ended,
        "sim_s": round(world.time, 1),
        "passed_at": passed_at,
        "fell_at": fell_at,
        "saves": len(notes),
        "refused": sum("refused" in note for note in notes),
        "tools": dict(report.tools),
        "turns": report.turns,
        "tokens": report.tokens(),
        "cost_usd": report.cost_usd,
        "slip_s": round(slip, 2),
        "said": report.said,
    }


def request(task: Task, limit: float) -> str:
    """What the agent is told: the task and its time limit. The world's clock starts
    with the trial, so the limit is also the sim time it ends at."""
    return f"{task.sentence} You have until {limit:g} s. Do not stop before the time limit."


def _empty(folder: Path) -> None:
    """Start the agent's folder empty: nothing from an earlier trial carries over."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)


def _free_port() -> int:
    port = FIRST_PORT
    while not port_is_free(HOST, port):
        port += 1
    return port


def _wait_for(port: int, timeout: float = 10.0) -> None:
    """Until the robot's server answers: an agent that finds no server gets no robot."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((HOST, port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.05)
    raise RuntimeError(f"the robot's server did not start on port {port}")


def _follow(stream, agent, report: Report, transcript: Path | None) -> None:
    """Read the agent's output as it comes, printing what it says."""
    out = transcript.open("w") if transcript else None
    try:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            for shown in agent.read(event, report):
                if shown["type"] == "text":
                    said = " ".join(shown["text"].split())
                    print(f"agent: {said[:SAID_CHARS]}{'…' if len(said) > SAID_CHARS else ''}", flush=True)
            if out:
                out.write(json.dumps(_without_pictures(event)) + "\n")
    finally:
        if out:
            out.close()


def _without_pictures(value):
    """The event with each picture's data replaced by its length, so transcripts stay small."""
    if isinstance(value, dict):
        if value.get("type") in ("base64", "image") and isinstance(value.get("data"), str):
            return {**value, "data": f"<{len(value['data'])} base64 characters>"}
        return {key: _without_pictures(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_pictures(item) for item in value]
    return value


def _stop(process: subprocess.Popen) -> None:
    """Interrupt the agent as Ctrl-C would, so it still reports what it used; kill it if it lingers."""
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=STOP_GRACE)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _tail(lines: list[str], chars: int = 500) -> str:
    return "".join(lines).strip()[-chars:] or "no output"


def _version() -> str:
    """The repository's commit, marked dirty if changed since: the guide changes often,
    so scores only compare within one version."""
    git = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"], capture_output=True, text=True)
    return git.stdout.strip() or "unknown"
