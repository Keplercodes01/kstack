"""Updates: opening kstack first installs the latest release, if it is newer.

Only a copy installed from GitHub with `uv tool install` updates itself; a clone, or a
copy installed from a folder, is left alone. It happens before the world starts, so a
running world never mixes old and new code. Offline, or when anything fails, the
version already here starts. `kstack --auto-update off` turns it off for good.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.request
from importlib import metadata
from pathlib import Path

REPO = "https://github.com/Keplercodes01/kstack"
OFF = Path.home() / ".config" / "kstack" / "auto-update-off"  # there while updates are turned off
UPDATED_FROM = "KSTACK_UPDATED_FROM"  # tells the new version, started in our place, what it replaced
CHECK_TIMEOUT = 3  # seconds to ask GitHub before starting anyway
INSTALL_TIMEOUT = 180


def choose(on: bool) -> None:
    """Remember whether to update, for the app too."""
    if on:
        OFF.unlink(missing_ok=True)
    else:
        OFF.parent.mkdir(parents=True, exist_ok=True)
        OFF.touch()


def update(ports: set[int]) -> str | None:
    """Install a newer release and start it in place of this process. Comes back when there
    is nothing to do, with the version if this process is the new one, just updated."""
    before = os.environ.pop(UPDATED_FROM, None)
    if before:  # just updated; never twice in a row
        now = metadata.version("kstack")
        return now if now != before else None
    if OFF.exists() or not _from_github() or any(_in_use(port) for port in ports):
        return None
    uv = shutil.which("uv")
    here, latest = metadata.version("kstack"), _latest()
    if not uv or not latest or _numbers(latest) <= _numbers(here):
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
        return None
    command = str(Path(sys.argv[0]).absolute())
    os.execve(command, [command, *sys.argv[1:]], {**os.environ, UPDATED_FROM: here})  # same process id, which the app watches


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
