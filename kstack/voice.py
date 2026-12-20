"""The robot's voice: macOS's own text to speech, the `say` command.

It runs on this Mac with no key and no network. Each line is spoken in the
background, so the world never waits for it, and a new line cuts off the one
still being spoken, as one mouth would. With no name it is silent: the world
still notes what was said.
"""

import re
import shutil
import subprocess

DEFAULT_VOICE = "Daniel"  # a calm British English voice that comes with macOS


class Voice:
    def __init__(self, name: str | None = DEFAULT_VOICE):
        self.name = name  # which macOS voice, or None for none
        self._speaking: subprocess.Popen | None = None

    def __call__(self, words: str) -> None:
        self.stop()
        if not self.name:
            return
        self._speaking = subprocess.Popen(
            ["say", "-v", self.name, words], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )

    def stop(self) -> None:
        if self._speaking and self._speaking.poll() is None:
            self._speaking.terminate()
        self._speaking = None


def voices() -> list[str]:
    """The English voices installed on this Mac, by name, as `say -v` takes them."""
    if not shutil.which("say"):
        return []
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    return [m[1] for m in re.finditer(r"^(.+?)\s+en_\w+\s+#", listing, re.MULTILINE)]


def voice() -> Voice | None:
    """The voice, or None on a computer without `say`: the robot then speaks silently."""
    return Voice() if shutil.which("say") else None
