import itertools
import math
from collections.abc import Sequence
from typing import Literal

from pyscribe.domain.cuts import Cut, cut_at, with_cut, without_span

type Span = tuple[float, float]
type State = Literal["included", "selected", "excluded"]
SHORTEST_VIEW_S = 2.0
RULER_STEPS_S = (0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200)
MOST_TICKS = 8


class Selection:
    def __init__(self, duration_s: float) -> None:
        self._duration_s = duration_s
        self.selected: Span | None = None
        self.cursor: float | None = None
        self._anchor: float | None = None
        self._slop_s = 0.0
        self._edge: int | None = None

    def press(self, at_s: float, *, shift: bool, slop_s: float) -> None:
        at = self._within(at_s)
        if shift and self.selected is not None:
            start, end = self.selected
            self._edge = 0 if abs(at - start) <= abs(at - end) else 1
            self.move(at)
        elif shift and self.cursor is not None:
            self.selected = (min(self.cursor, at), max(self.cursor, at))
            self._edge = 0 if at <= self.cursor else 1
        else:
            self._anchor, self._slop_s = at, slop_s

    def move(self, to_s: float) -> None:
        at = self._within(to_s)
        if self._edge is not None and self.selected is not None:
            other = self.selected[1 - self._edge]
            self.selected = (min(at, other), max(at, other))
            self._edge = 0 if at < other else 1
        elif self._anchor is not None and abs(at - self._anchor) > self._slop_s:
            self.selected = (min(self._anchor, at), max(self._anchor, at))
            self.cursor = None
            self._slop_s = 0.0

    def release(self) -> None:
        if self._anchor is not None and (self._slop_s or self.selected is None):
            self.cursor, self.selected = self._anchor, None
        self._anchor, self._edge = None, None

    def grab(self, edge: int) -> None:
        if self.selected is not None:
            self._edge = edge

    def nudge(self, edge: int, by_s: float) -> None:
        if self.selected is None:
            return
        start, end = self.selected
        if edge == 0:
            self.selected = (min(self._within(start + by_s), end), end)
        else:
            self.selected = (start, max(self._within(end + by_s), start))

    def clear(self) -> None:
        self.selected = self.cursor = self._anchor = self._edge = None

    def _within(self, at_s: float) -> float:
        return min(self._duration_s, max(0.0, at_s))


class CutDraft:
    def __init__(self, cuts: Sequence[Cut], duration_s: float) -> None:
        self.cuts = self._saved = tuple(cuts)
        self._duration_s = duration_s

    @property
    def changed(self) -> bool:
        return self.cuts != self._saved

    def include(self, span: Span) -> None:
        self.cuts = without_span(self.cuts, *span)

    def exclude(self, span: Span) -> None:
        self.cuts = with_cut(self.cuts, *span, duration_s=self._duration_s)

    def mark(self, selection: Selection, *, exclude: bool) -> None:
        if selection.selected is not None:
            (self.exclude if exclude else self.include)(selection.selected)


def segments(
    cuts: Sequence[Cut], selected: Span | None, start_s: float, end_s: float
) -> list[tuple[float, float, State]]:
    edges = {start_s, end_s}
    for cut in cuts:
        edges.update((cut.start_s, cut.end_s))
    edges.update(selected or ())
    inside = sorted(edge for edge in edges if start_s <= edge <= end_s)
    parts: list[tuple[float, float, State]] = []
    for start, end in itertools.pairwise(inside):
        state = _state(cuts, selected, (start + end) / 2)
        if parts and parts[-1][2] == state:
            parts[-1] = (parts[-1][0], end, state)
        else:
            parts.append((start, end, state))
    return parts


def _state(cuts: Sequence[Cut], selected: Span | None, at_s: float) -> State:
    if selected is not None and selected[0] <= at_s < selected[1]:
        return "selected"
    return "excluded" if cut_at(cuts, at_s) is not None else "included"


class Window:
    def __init__(self, duration_s: float) -> None:
        self._duration_s = duration_s
        self._shortest_s = min(SHORTEST_VIEW_S, duration_s)
        self.start_s, self.end_s = 0.0, duration_s

    def zoom(self, factor: float, *, around_s: float) -> None:
        span = self.end_s - self.start_s
        share = (around_s - self.start_s) / span
        wider = min(self._duration_s, max(self._shortest_s, span * factor))
        self.show(around_s - share * wider, around_s - share * wider + wider)

    def scroll(self, by_s: float) -> None:
        self.show(self.start_s + by_s, self.end_s + by_s)

    def show(self, start_s: float, end_s: float) -> None:
        span = min(self._duration_s, max(self._shortest_s, end_s - start_s))
        middle = (start_s + end_s) / 2 if end_s - start_s < span else None
        start = start_s if middle is None else middle - span / 2
        start = min(max(0.0, start), self._duration_s - span)
        self.start_s, self.end_s = start, start + span

    def stretch(self, edge: int, to_s: float) -> None:
        if edge == 0:
            start = min(max(0.0, to_s), self.end_s - self._shortest_s)
            self.start_s = start
        else:
            self.end_s = max(min(self._duration_s, to_s), self.start_s + self._shortest_s)

    def fit(self) -> None:
        self.show(0.0, self._duration_s)

    def follow(self, at_s: float) -> None:
        span = self.end_s - self.start_s
        if self.end_s < at_s <= self.end_s + span:
            self.show(self.end_s, self.end_s + span)
        elif not self.start_s <= at_s <= self.end_s:
            self.show(at_s, at_s + span)

    def at(self, fraction: float) -> float:
        return self.start_s + fraction * (self.end_s - self.start_s)

    def fraction(self, at_s: float) -> float:
        return (at_s - self.start_s) / (self.end_s - self.start_s)


def ruler_ticks(start_s: float, end_s: float) -> list[float]:
    span = end_s - start_s
    hours = 3600 * math.ceil(span / 3600 / (MOST_TICKS - 1))
    step = next((s for s in RULER_STEPS_S if span / s < MOST_TICKS), hours)
    marks = (n * step for n in range(math.ceil(start_s / step), math.floor(end_s / step) + 1))
    return [mark for mark in marks if start_s <= mark <= end_s]


def format_tenths(seconds: float) -> str:
    tenths = max(0, math.floor(seconds * 10 + 1e-6))
    whole, tenth = divmod(tenths, 10)
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    shown = f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
    return f"{shown}.{tenth}"
