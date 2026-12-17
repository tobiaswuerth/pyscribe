"""What the audio editor's page script reports, applied to what is being edited.

The script runs in the page, so what it sends is checked like any input: a report that is not
what the script sends changes nothing.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pyscribe.domain.cut_edit import CutDraft, Selection, Window

type NavHow = Literal["start", "end", "pan"]


@dataclass
class Editing:
    duration_s: float
    draft: CutDraft
    selection: Selection = field(init=False)
    window: Window = field(init=False)
    nav: tuple[NavHow, float, float, float] | None = None

    def __post_init__(self) -> None:
        self.selection = Selection(self.duration_s)
        self.window = Window(self.duration_s)


type Apply = Callable[[Editing, object], bool]


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _fraction(value: object) -> float | None:
    number = _number(value)
    return None if number is None else min(1.0, max(0.0, number))


def _edge(value: object) -> int | None:
    match value:
        case int() as edge if edge in (0, 1) and not isinstance(edge, bool):
            return edge
        case _:
            return None


def press(editing: Editing, args: object) -> bool:
    match args:
        case [at, bool() as shift, slop] if (f := _fraction(at)) is not None and (
            s := _fraction(slop)
        ) is not None:
            span = editing.window.end_s - editing.window.start_s
            editing.selection.press(editing.window.at(f), shift=shift, slop_s=s * span)
            return True
        case _:
            return False


def move(editing: Editing, args: object) -> bool:
    f = _fraction(args)
    if f is None:
        return False
    editing.selection.move(editing.window.at(f))
    return True


def release(editing: Editing, args: object) -> bool:
    if not move(editing, args):
        return False
    editing.selection.release()
    return True


def grab(editing: Editing, args: object) -> bool:
    edge = _edge(args)
    if edge is None:
        return False
    editing.selection.grab(edge)
    return True


def nudge(editing: Editing, args: object) -> bool:
    match args:
        case [edge, by] if (e := _edge(edge)) is not None and (b := _number(by)) is not None:
            editing.selection.nudge(e, b)
            return True
        case _:
            return False


def clear(editing: Editing, _: object) -> bool:
    editing.selection.clear()
    return True


def zoom(editing: Editing, args: object) -> bool:
    match args:
        case [factor, at] if (
            (k := _number(factor)) is not None and k > 0 and (f := _fraction(at)) is not None
        ):
            editing.window.zoom(k, around_s=editing.window.at(f))
            return True
        case _:
            return False


def scroll(editing: Editing, args: object) -> bool:
    by = _number(args)
    if by is None:
        return False
    editing.window.scroll(by * (editing.window.end_s - editing.window.start_s))
    return True


def follow(editing: Editing, args: object) -> bool:
    at = _number(args)
    if at is None:
        return False
    editing.window.follow(at)
    return True


def nav_press(editing: Editing, args: object) -> bool:
    match args:
        case [("start" | "end" | "pan" | "jump") as how, at] if (f := _fraction(at)) is not None:
            window, at_s = editing.window, f * editing.duration_s
            if how == "jump":
                half = (window.end_s - window.start_s) / 2
                window.show(at_s - half, at_s + half)
            editing.nav = ("pan" if how == "jump" else how, at_s, window.start_s, window.end_s)
            return True
        case _:
            return False


def nav_move(editing: Editing, args: object) -> bool:
    f = _fraction(args)
    if f is None or editing.nav is None:
        return False
    how, from_s, start_s, end_s = editing.nav
    at_s = f * editing.duration_s
    if how == "start":
        editing.window.stretch(0, at_s)
    elif how == "end":
        editing.window.stretch(1, at_s)
    else:
        editing.window.show(start_s + at_s - from_s, end_s + at_s - from_s)
    return True
