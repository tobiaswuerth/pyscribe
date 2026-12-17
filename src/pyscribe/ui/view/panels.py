from collections.abc import Callable
from dataclasses import dataclass

from nicegui import ui
from nicegui.events import ValueChangeEventArguments

from pyscribe.ui.control.layout import (
    PANEL_NARROWEST,
    PANEL_WIDEST,
    RAIL_PX,
    Panel,
    folded_for_space,
)
from pyscribe.ui.view.window import Window


@dataclass(slots=True)
class Side:
    panel: Panel
    splitter: ui.splitter
    content: ui.element
    rail: ui.element


class Panels:
    def __init__(self, w: Window) -> None:
        self._w = w
        self._sides: dict[Panel, Side] = {}
        self._window: float | None = None
        self._squeezed: frozenset[Panel] = frozenset()
        self._pinned: Panel | None = None
        self._held = False
        """A panel opened by hand folds no other: the steps scroll instead, until the window's
        width changes."""

    def splitter(self, panel: Panel, *, reverse: bool) -> ui.splitter:
        splitter = ui.splitter(reverse=reverse, limits=(PANEL_NARROWEST, PANEL_WIDEST))
        splitter.props("unit=px").classes("ps-splitter w-full")
        splitter.on_value_change(lambda e, panel=panel: self._dragged(panel, e))
        return splitter

    def add(
        self, panel: Panel, splitter: ui.splitter, content: ui.element, rail: ui.element
    ) -> None:
        self._sides[panel] = Side(panel, splitter, content, rail)
        self._show(self._sides[panel])

    def toggle(self, panel: Panel) -> Callable[[], None]:
        def toggled() -> None:
            layout = self._w.c.layout
            shown = layout.panel(panel).open and panel not in self._squeezed
            if not shown:
                self._pinned, self._held = panel, True
            self._w.feedback.guard(lambda: layout.set_open(panel, is_open=not shown))
            self._fit()

        return toggled

    def fit(self, window: float) -> None:
        self._held = self._held and window == self._window
        self._window = window
        self._fit()

    def _fit(self) -> None:
        squeezed: frozenset[Panel] = frozenset()
        if self._window is not None:
            layout = self._w.c.layout.current
            if self._pinned not in folded_for_space(self._window, layout):
                self._pinned = None  # the window has room for it again
            squeezed = folded_for_space(self._window, layout, opened_by_hand=self._pinned)
            if self._held:
                squeezed &= self._squeezed - {self._pinned}
        self._squeezed = squeezed
        for side in self._sides.values():
            self._show(side)

    def _show(self, side: Side) -> None:
        state = self._w.c.layout.panel(side.panel)
        is_open, width = state.open and side.panel not in self._squeezed, state.width
        side.content.set_visibility(is_open)
        side.rail.set_visibility(not is_open)
        limits = [PANEL_NARROWEST, PANEL_WIDEST] if is_open else [RAIL_PX, RAIL_PX]
        side.splitter.props["limits"] = limits
        if is_open:
            side.splitter.props(remove="disable")
        else:
            side.splitter.props("disable")
        side.splitter.set_value(width if is_open else RAIL_PX)
        side.splitter.mark(f"splitter-{side.panel}")

    def _dragged(self, panel: Panel, event: ValueChangeEventArguments[float]) -> None:
        layout = self._w.c.layout
        if layout.panel(panel).open and event.value != RAIL_PX:
            self._w.feedback.guard(lambda: layout.set_width(panel, float(event.value)))
            self._fit()  # a wider panel can leave too little room for the other
