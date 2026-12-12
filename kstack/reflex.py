"""The reflex file: rules the world carries out at once, faster than the agent can think.

    when gravity_pelvis_z above -0.97  left_knee 40 right_knee 40 left_knee.stiffness 2

Each line names one sense from the real line (a joint's angle, the pelvis,
gravity, touch or shear), `above` or `below` a value, then channel values as in
the motion file. The world checks the rules every REFLEX_PERIOD. The first time
a rule's sense is past its value, the rule fires: its channels take its values
at once and hold them, ignoring the motion file, until a new motion file is
taken. Each rule fires once; saving the reflex file arms every rule again.

The agent writes the rules. The harness only carries them out.
"""

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from .body import BASE_NAMES, GRAVITY_NAMES, Body, Channel

REFLEX_PERIOD = 0.01  # seconds between checks; a human spinal reflex takes about 0.03 s


class ReflexError(Exception):
    """The reflex file was refused. The message names the line and the reason."""


@dataclass(frozen=True)
class Rule:
    line: int  # line number in the file, for notes
    sense: str
    above: bool  # fires when the sense is above the value, else below it
    value: float
    targets: tuple[tuple[str, float], ...]

    def holds(self, reading: float) -> bool:
        return reading > self.value if self.above else reading < self.value


def sense_names(body: Body) -> list[str]:
    """Every name the real line can carry: what a rule can watch."""
    return body.names + (list(BASE_NAMES) if body.full else []) + list(GRAVITY_NAMES) + body.touch_names


def parse(text: str, senses: list[str], channels: list[Channel]) -> list[Rule]:
    known_senses = set(senses)
    by_name = {channel.name: channel for channel in channels}
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        content = raw.split("#", 1)[0].strip()
        if not content:
            continue
        where = f"line {number}"
        tokens = content.split()
        if tokens[0] != "when" or len(tokens) < 6 or len(tokens) % 2 != 0:
            raise ReflexError(f"{where}: expected 'when <sense> above|below <value> <channel> <value> ...'")
        sense, side, threshold = tokens[1:4]
        if sense not in known_senses:
            raise ReflexError(f"{where}: unknown sense '{sense}'; senses are the names on the real line")
        if side not in ("above", "below"):
            raise ReflexError(f"{where}: expected 'above' or 'below' after {sense}, got '{side}'")
        value = _number(threshold, where, sense)
        targets, seen = [], set()
        for name, raw_value in zip(tokens[4::2], tokens[5::2]):
            channel = by_name.get(name)
            if channel is None:
                raise ReflexError(f"{where}: unknown joint or channel '{name}'")
            if name in seen:
                raise ReflexError(f"{where}: '{name}' appears twice in one rule")
            seen.add(name)
            target = _number(raw_value, where, name)
            if not channel.lower <= target <= channel.upper:
                raise ReflexError(
                    f"{where}: {name} {target:g} {channel.unit} is outside its limits "
                    f"[{channel.lower:.4g}, {channel.upper:.4g}]"
                )
            targets.append((name, target))
        rules.append(Rule(number, sense, side == "above", value, tuple(targets)))
    return rules


def reader(body: Body, names: list[str]) -> Callable[[mujoco.MjData], np.ndarray]:
    """A function reading just these senses, computing only the kinds they need."""
    kinds = [(body.names, body.measured), (GRAVITY_NAMES, body.gravity), (body.touch_names, body.touch)]
    if body.full:
        kinds.append((BASE_NAMES, body.base))
    picks = []
    for name in names:
        for kind, (kind_names, read) in enumerate(kinds):
            if name in kind_names:
                picks.append((kind, list(kind_names).index(name)))
                break

    def read(data: mujoco.MjData) -> np.ndarray:
        values = {kind: kinds[kind][1](data) for kind in {kind for kind, _ in picks}}
        return np.array([values[kind][index] for kind, index in picks])

    return read


def _number(text: str, where: str, name: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ReflexError(f"{where}: value '{text}' for {name} is not a number") from None
    if not np.isfinite(value):
        raise ReflexError(f"{where}: value for {name} must be finite, got {text}")
    return value
