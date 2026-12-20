"""The motion file: parsing, the safety check, and the paths the motors follow.

    @ 0.8 right_shoulder_pitch -90.0 right_elbow 45.0 right_elbow.stiffness 2

Each row is an absolute time in seconds plus absolute values for the channels
that change: a joint's name sets its target angle in degrees, and
<joint>.stiffness, <joint>.damping and <joint>.torque set its motor. A channel
changes in a straight line from where it is commanded now, or from its previous
future row, and arrives at the new row's time. Channels not mentioned hold.

A row may also speak: `say "<words>"` anywhere in it, or alone. The words are
said aloud when the row's time comes; inside the quotes '#' is not a comment.

Rows at or before the current time are ignored: they have passed. The world
does not wait for the agent, so a row can pass while it is still being written.
"""

import re
from dataclasses import dataclass

import numpy as np

from .body import Channel

Paths = list[tuple[np.ndarray, np.ndarray]]  # per channel: times, values


class MotionError(Exception):
    """The motion file was refused. The message names the line and the reason."""


@dataclass(frozen=True)
class Row:
    line: int  # line number in the file, for error messages
    time: float
    targets: tuple[tuple[str, float], ...]
    speech: str | None = None  # words to say aloud at this row's time


SAY = re.compile(r'(?<!\S)say\s+"([^"]*)"')


def _strip_comment(line: str) -> tuple[str, bool]:
    """The line up to its first '#' outside double quotes, and whether a quote was left open."""
    quoted = False
    for i, char in enumerate(line):
        if char == '"':
            quoted = not quoted
        elif char == "#" and not quoted:
            return line[:i], False
    return line, quoted


def parse(text: str, channel_names: list[str]) -> list[Row]:
    known = set(channel_names)
    rows: list[Row] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content, open_quote = _strip_comment(raw)
        content = content.strip()
        if not content:
            continue
        where = f"line {number}"
        if open_quote:
            raise MotionError(f"{where}: a double quote is not closed")
        said = SAY.findall(content)
        if len(said) > 1:
            raise MotionError(f"{where}: 'say' appears twice in one row")
        speech = said[0].strip() if said else None
        if speech == "":
            raise MotionError(f'{where}: say has no words; write say "<words>"')
        tokens = SAY.sub(" ", content).split()
        if "say" in tokens or any('"' in token for token in tokens):
            raise MotionError(f'{where}: the words to say go in double quotes right after it: say "<words>"')
        if not tokens or tokens[0] != "@":
            got = tokens[0] if tokens else content
            raise MotionError(f"{where}: a row must start with '@ <seconds>', got '{got}'")
        if len(tokens) < (2 if speech else 4) or len(tokens) % 2 != 0:
            raise MotionError(f"{where}: expected '@ <seconds> <channel> <value> ...'")
        try:
            time = float(tokens[1])
        except ValueError:
            raise MotionError(f"{where}: time '{tokens[1]}' is not a number") from None
        if not np.isfinite(time) or time < 0:
            raise MotionError(f"{where}: time must be a finite number >= 0, got {tokens[1]}")
        if rows and time <= rows[-1].time:
            raise MotionError(
                f"{where}: time {time:g} does not come after the previous row's "
                f"time {rows[-1].time:g}; rows must be in increasing time order"
            )
        targets = []
        seen = set()
        for name, value in zip(tokens[2::2], tokens[3::2]):
            if name not in known:
                raise MotionError(f"{where}: unknown joint or channel '{name}'")
            if name in seen:
                raise MotionError(f"{where}: '{name}' appears twice in one row")
            seen.add(name)
            try:
                number_value = float(value)
            except ValueError:
                raise MotionError(f"{where}: value '{value}' for {name} is not a number") from None
            if not np.isfinite(number_value):
                raise MotionError(f"{where}: value for {name} must be finite, got {value}")
            targets.append((name, number_value))
        rows.append(Row(line=number, time=time, targets=tuple(targets), speech=speech))
    return rows


def plan(rows: list[Row], channels: list[Channel], now: float, current: np.ndarray) -> Paths:
    """Check every future row and return each channel's path from `now`.

    `current` is what each channel is commanded to at `now`. Rows at or before
    `now` are ignored. Raises MotionError naming the first row outside the range
    of a channel that is not clipped (stiffness and damping); a clipped channel
    (an angle) takes any value, and `sample` stops it at its limit. There is no
    speed limit: a fast move is the motors' to make, as fast as physics lets them.
    """
    index = {channel.name: i for i, channel in enumerate(channels)}
    times = [[now] for _ in channels]
    values = [[float(value)] for value in current]
    for row in rows:
        if row.time <= now:
            continue
        for name, target in row.targets:
            i = index[name]
            channel = channels[i]
            where = f"line {row.line} (time {row.time:g}): {name}"
            if not channel.clipped and not channel.lower <= target <= channel.upper:
                raise MotionError(
                    f"{where} {target:g} {channel.unit} is outside its limits "
                    f"[{channel.lower:.4g}, {channel.upper:.4g}]"
                )
            times[i].append(row.time)
            values[i].append(target)
    return [(np.array(t), np.array(v)) for t, v in zip(times, values)]


def bounds(channels: list[Channel]) -> tuple[np.ndarray, np.ndarray]:
    """Where each clipped channel stops; a channel that is not clipped never needs it."""
    inf = float("inf")
    lower = np.array([c.lower if c.clipped else -inf for c in channels])
    upper = np.array([c.upper if c.clipped else inf for c in channels])
    return lower, upper


def sample(paths: Paths, time: float, limits: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Commanded value of every channel at `time`; each holds after its last row and,
    given `limits` from `bounds`, stops at its limit."""
    values = np.array([np.interp(time, t, v) for t, v in paths])
    return values if limits is None else np.clip(values, *limits)
