"""The motion file: parsing, the safety check, and the paths the motors follow.

    @ 0.8 right_shoulder_pitch -90.0 right_elbow 45.0 right_elbow.stiffness 2

Each row is an absolute time in seconds plus absolute values for the channels
that change: a joint's name sets its target angle in degrees, and
<joint>.stiffness, <joint>.damping and <joint>.torque set its motor. A channel
changes in a straight line from where it is commanded now, or from its previous
future row, and arrives at the new row's time. Channels not mentioned hold.

A row may also speak: `say "<words>"` anywhere in it, or alone. The words are
said aloud when the row's time comes; inside the quotes '#' is not a comment.

A row may count from the one before it instead of giving its time, and a bare
'@' starts a motion as soon as it can: right after the rows before it or, if
those have passed, the moment the save lands. The world fills in that time.

    @
    +0.8 right_shoulder_pitch -90
    +0.5 right_elbow 45

Once begun, a bare '@' keeps its time through later saves, for as long as the
row after it stays the same. The same motion may be there more than once: when a copy
that is over is deleted, the one playing goes on. Past `parse`, every row has an absolute time.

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
    opening: str | None = None  # a bare '@' only: the text of the row after it, which it is known by


Starts = list[tuple[str, float]]  # each bare '@' of a file: its opening and the time it was given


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


def starts(rows: list[Row]) -> Starts:
    return [(row.opening, row.time) for row in rows if row.opening is not None]


def _kept(openings: list[str], before: Starts, now: float) -> list[float | None]:
    """For each bare '@' of a new file, by its opening, the time it had in the file `before`,
    or None if it is new. The same motion may be there more than once, so what is left of the
    old file is found as a whole: motions that are over were deleted, one after the
    other and as few as fit, and perhaps those still to come. Failing that, each goes on from the
    next one like it."""
    begun = [start for start in before if start[1] <= now]
    for old in (list(before), begun):
        for first in range(len(begun)):  # from the top of the file, or failing that from further down
            for gone in range(len(begun) - first):  # never the one playing, the last begun
                left = old[:first] + old[first + gone :]
                if openings[: len(left)] == [opening for opening, _ in left]:
                    return [time for _, time in left] + [None] * (len(openings) - len(left))
    kept, left = [], list(before)
    for opening in openings:
        same = next((j for j, (known_by, _) in enumerate(left) if known_by == opening), None)
        kept.append(None if same is None else left[same][1])
        if same is not None:
            del left[: same + 1]
    return kept


def parse(text: str, channel_names: list[str], now: float = 0.0, before: Starts = ()) -> list[Row]:
    """The file's rows, each with its absolute time. `now` is when the save landed and
    `before` the `starts` of the file it replaces: what a bare '@' is filled in from."""
    known = set(channel_names)
    lines = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content, open_quote = _strip_comment(raw)
        if open_quote:
            raise MotionError(f"line {number}: a double quote is not closed")
        if content.strip():
            lines.append((number, content.strip()))
    openings = {
        i: " ".join(lines[i + 1][1].split()) if i + 1 < len(lines) else "" for i, (_, content) in enumerate(lines) if content == "@"
    }
    kept = dict(zip(openings, _kept(list(openings.values()), before, now)))
    rows: list[Row] = []
    for i, (number, content) in enumerate(lines):
        where = f"line {number}"
        if content == "@":
            # one that has begun keeps its time; one still waiting is worked out again
            time = now if kept[i] is None else min(now, kept[i])
            if rows:
                time = max(time, rows[-1].time)
            rows.append(Row(line=number, time=time, targets=(), opening=openings[i]))
            continue
        said = SAY.findall(content)
        if len(said) > 1:
            raise MotionError(f"{where}: 'say' appears twice in one row")
        speech = said[0].strip() if said else None
        if speech == "":
            raise MotionError(f'{where}: say has no words; write say "<words>"')
        tokens = SAY.sub(" ", content).split()
        if "say" in tokens or any('"' in token for token in tokens):
            raise MotionError(f'{where}: the words to say go in double quotes right after it: say "<words>"')
        if tokens and tokens[0].startswith("+") and tokens[0] != "+":
            tokens[:1] = ["+", tokens[0][1:]]
        if not tokens or tokens[0] not in ("@", "+"):
            got = tokens[0] if tokens else content
            raise MotionError(f"{where}: a row must start with '@ <seconds>' or '+<seconds>', got '{got}'")
        mark = tokens[0]
        if mark == "@" and (len(tokens) == 1 or tokens[1] in known or tokens[1].startswith("+")):
            raise MotionError(f"{where}: a bare '@' stands alone on its line; what it starts goes in the '+<seconds>' rows after it")
        if len(tokens) < (2 if speech else 4) or len(tokens) % 2 != 0:
            raise MotionError(f"{where}: expected '{mark}{' ' if mark == '@' else ''}<seconds> <channel> <value> ...'")
        try:
            time = float(tokens[1])
        except ValueError:
            raise MotionError(f"{where}: time '{tokens[1]}' is not a number") from None
        if mark == "+":
            if not np.isfinite(time) or time <= 0:
                raise MotionError(f"{where}: '+' takes a finite number of seconds above 0, got {tokens[1]}")
            if not rows:
                raise MotionError(f"{where}: '+{tokens[1]}' has no row before it to count from; put a bare '@' first")
            time = round(rows[-1].time + time, 6)
        elif not np.isfinite(time) or time < 0:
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
        if row.opening is not None:  # everything holds until a bare '@', so what follows starts there
            for channel_times, channel_values in zip(times, values):
                if channel_times[-1] < row.time:
                    channel_times.append(row.time)
                    channel_values.append(channel_values[-1])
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
