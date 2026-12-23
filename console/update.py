"""Updates: every time the page is opened, kstack looks for a newer release and the page offers it.

Starting never waits for this: the world is up first, and GitHub is asked in the background.
Only a copy installed from GitHub with `uv tool install` updates itself; a clone, or a
copy installed from a folder, is left alone. Nothing is downloaded without a yes. After one
the world ends before anything is installed, so a running world never mixes old and new code;
updating.html says what is happening, in the same tab, which then becomes the new console.
When the install fails, the version already here starts again. After a no, the next opening
of the page asks again. `kstack --auto-update off` stops the asking for good.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

REPO = "https://github.com/Keplercodes01/kstack"
OFF = Path.home() / ".config" / "kstack" / "auto-update-off"  # there while updates are turned off
UPDATED_FROM = "KSTACK_UPDATED_FROM"  # tells the new version, started in our place, what it replaced
FAILED = "KSTACK_UPDATE_FAILED"  # tells this version, started again, what could not be installed
CHECK_TIMEOUT = 10  # seconds for each step of asking GitHub; nothing waits for it
INSTALL_TIMEOUT = 180
PAGE = Path(__file__).with_name("updating.html")
PAGE_OPEN = "KSTACK_PAGE_OPEN"  # tells the new version that a tab is waiting for it
SAY_FAILED = 2.5  # seconds the page says so before the console takes its place
STILL_OPEN = 5  # seconds since the tab last asked; it asks every second


def choose(on: bool) -> None:
    """Remember whether to ask about updates, for the app too."""
    if on:
        OFF.unlink(missing_ok=True)
    else:
        OFF.parent.mkdir(parents=True, exist_ok=True)
        OFF.touch()


class Waiting:
    """The page that shows an update installing, on the console's port between the old one and the new."""

    def __init__(self, port: int, here: str, latest: str):
        since = time.monotonic()
        self.failed = False
        self.asked: float | None = None  # when a tab last asked how it is going
        words = {"here": here, "latest": latest, "repo": REPO, "minutes": str(INSTALL_TIMEOUT // 60)}
        text = PAGE.read_text()  # now: the install replaces the file
        for name, word in words.items():
            text = text.replace("{{" + name + "}}", word)
        waiting = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/updating":
                    waiting.asked = time.monotonic()
                    state = {"seconds": int(waiting.asked - since), "failed": waiting.failed}
                    self._send("application/json", json.dumps(state).encode())
                else:
                    self._send("text/html; charset=utf-8", text.encode())

            def _send(self, kind: str, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> bool:
        """Free the port for the console. Says whether a tab is still open, waiting for it."""
        self.server.shutdown()
        self.server.server_close()
        return self.asked is not None and time.monotonic() - self.asked < STILL_OPEN


def page_is_open() -> bool:
    """Whether a tab from the update is waiting to become the console. Asked once."""
    return os.environ.pop(PAGE_OPEN, None) is not None


def outcome() -> str | None:
    """What the console should say about the update that started this process, if one did. Asked once."""
    before, failed = os.environ.pop(UPDATED_FROM, None), os.environ.pop(FAILED, None)
    now = metadata.version("kstack") if before or failed else None
    if failed:
        return f"the update to {failed} failed, still on {now}"
    return f"updated to {now}" if before and now != before else None


def newer(others: set[int]) -> dict[str, str] | None:
    """The version here and the latest release, if that is newer and can be installed. Not while
    another kstack answers on one of the ports `others`: its files must not change. Takes as
    long as the network does."""
    if OFF.exists() or not _from_github() or not shutil.which("uv") or any(_in_use(port) for port in others):
        return None
    here, latest = metadata.version("kstack"), _latest()
    if not latest or _numbers(latest) <= _numbers(here):
        return None
    return {"here": here, "latest": latest}


def install(here: str, latest: str, port: int) -> None:
    """Install the release `latest`, with a page on `port` that says so, and start it in place
    of this process; if that fails, start the version here again. The world must have ended."""
    print(f"updating kstack {here} to {latest}", flush=True)
    try:
        waiting = Waiting(port, here, latest)
    except OSError:
        waiting = None  # the port is taken: install without the page
    environ = {**os.environ, UPDATED_FROM: here}
    try:
        subprocess.run(
            [shutil.which("uv") or "uv", "tool", "install", f"git+{REPO}@v{latest}"],
            check=True, capture_output=True, text=True, timeout=INSTALL_TIMEOUT,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as error:
        said = (getattr(error, "stderr", None) or str(error)).strip()
        print(f"the update failed, starting {here}: {said}", flush=True)
        environ = {**os.environ, FAILED: latest}
        if waiting:
            waiting.failed = True
            time.sleep(SAY_FAILED)  # long enough for the page to hear it
    if waiting and waiting.close():
        environ[PAGE_OPEN] = "1"
    command = str(Path(sys.argv[0]).absolute())
    os.execve(command, [command, *sys.argv[1:]], environ)  # same process id, which the app watches


def _from_github() -> bool:
    """Whether this is the copy `uv tool install git+REPO` made."""
    if not (Path(sys.prefix) / "uv-receipt.toml").exists():
        return False
    try:
        source = json.loads(metadata.distribution("kstack").read_text("direct_url.json") or "{}")
    except (metadata.PackageNotFoundError, ValueError):
        return False
    return "vcs_info" in source and source.get("url", "").removesuffix(".git") == REPO


def _latest() -> str | None:
    """The latest release's version: GitHub sends /releases/latest on to its tag."""
    try:
        ask = urllib.request.Request(f"{REPO}/releases/latest", method="HEAD")
        with urllib.request.urlopen(ask, timeout=CHECK_TIMEOUT) as reply:
            found = re.search(r"/releases/tag/v(\d+(?:\.\d+)*)$", reply.geturl())
    except OSError:
        return None
    return found and found[1]


def _numbers(version: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", version))


def _in_use(port: int) -> bool:
    """Whether something answers there: a kstack already open."""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0
