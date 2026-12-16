"""Updates: opening kstack first asks whether to install the latest release, if it is newer.

Only a copy installed from GitHub with `uv tool install` updates itself; a clone, or a
copy installed from a folder, is left alone. It happens before the world starts, so a
running world never mixes old and new code. The page (updating.html) asks, and nothing is
downloaded without a yes; then it says what is happening, and the same tab becomes the
console. After a no, offline, or when anything fails, the version already here starts, and
the next opening asks again. `kstack --auto-update off` stops the asking for good.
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
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

REPO = "https://github.com/Keplercodes01/kstack"
OFF = Path.home() / ".config" / "kstack" / "auto-update-off"  # there while updates are turned off
UPDATED_FROM = "KSTACK_UPDATED_FROM"  # tells the new version, started in our place, what it replaced
CHECK_TIMEOUT = 3  # seconds to ask GitHub before starting anyway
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
    """The page that asks about an update and shows it installing, on the port where the
    console comes up next."""

    def __init__(self, port: int, here: str, latest: str):
        self.since = time.monotonic()
        self.failed = False
        self.yes: bool | None = None  # the answer, once there is one
        self.answered = threading.Event()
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
                    state = {"yes": waiting.yes, "seconds": int(waiting.asked - waiting.since), "failed": waiting.failed}
                    self._send("application/json", json.dumps(state).encode())
                else:
                    self._send("text/html; charset=utf-8", text.encode())

            def do_POST(self):
                if self.path in ("/yes", "/no") and waiting.yes is None:
                    waiting.asked = waiting.since = time.monotonic()
                    waiting.yes = self.path == "/yes"
                self._send("text/plain", b"ok")
                if waiting.yes is not None:
                    waiting.answered.set()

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
        webbrowser.open(f"http://127.0.0.1:{port}")

    def agreed(self) -> bool:
        """Wait for the answer, however long it takes: a closed tab can be opened again."""
        self.answered.wait()
        return self.yes

    def close(self) -> bool:
        """Free the port for the console. Says whether a tab is still open, waiting for it."""
        self.server.shutdown()
        self.server.server_close()
        return self.asked is not None and time.monotonic() - self.asked < STILL_OPEN


def page_is_open() -> bool:
    """Whether a tab from the update is waiting to become the console. Asked once."""
    return os.environ.pop(PAGE_OPEN, None) is not None


def update(ports: set[int], page: int | None = None) -> str | None:
    """Ask, with a page on the port `page`, whether to install a newer release; after a yes,
    install it and start it in place of this process. Comes back when there is nothing to do,
    with what the console should say about it: this process is the new version, just updated,
    or the update failed. Without a page there is nobody to ask, so nothing is installed."""
    before = os.environ.pop(UPDATED_FROM, None)
    if before:  # just updated; never twice in a row
        now = metadata.version("kstack")
        return f"updated to {now}" if now != before else None
    if OFF.exists() or not _from_github() or any(_in_use(port) for port in ports):
        return None
    uv = shutil.which("uv")
    here, latest = metadata.version("kstack"), _latest()
    if not uv or not latest or _numbers(latest) <= _numbers(here):
        return None
    out = f"kstack {latest} is out, this is {here}"
    try:
        waiting = Waiting(page, here, latest) if page else None
    except OSError:
        waiting = None
    if not waiting:
        print(out, flush=True)
        return None
    print(f"{out}: update or not? Answer at http://127.0.0.1:{page}", flush=True)
    if not waiting.agreed():
        _hand_over(waiting, os.environ)
        return None
    print(f"updating kstack {here} to {latest}", flush=True)
    try:
        subprocess.run(
            [uv, "tool", "install", f"git+{REPO}@v{latest}"],
            check=True, capture_output=True, text=True, timeout=INSTALL_TIMEOUT,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as error:
        said = (getattr(error, "stderr", None) or str(error)).strip()
        print(f"the update failed, starting {here}: {said}", flush=True)
        waiting.failed = True
        time.sleep(SAY_FAILED)  # long enough for the page to hear it
        _hand_over(waiting, os.environ)
        return f"the update to {latest} failed, still on {here}"
    environ = {**os.environ, UPDATED_FROM: here}
    _hand_over(waiting, environ)
    command = str(Path(sys.argv[0]).absolute())
    os.execve(command, [command, *sys.argv[1:]], environ)  # same process id, which the app watches


def _hand_over(waiting: Waiting, environ) -> None:
    """Close the page, and leave word in `environ` if its tab is there for the console."""
    if waiting.close():
        environ[PAGE_OPEN] = "1"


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
    """Whether something answers there: a kstack already open, whose files must not change."""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0
