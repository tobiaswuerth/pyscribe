from collections.abc import Callable
from functools import partial

import numpy as np
import numpy.typing as npt
from nicegui import run, ui
from nicegui.events import GenericEventArguments

from pyscribe.audio.peaks import view_columns
from pyscribe.domain.cut_edit import Window, format_tenths, ruler_ticks, segments
from pyscribe.ui.view import edit_events
from pyscribe.ui.view.edit_events import Apply, Editing
from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.wave import StateWave
from pyscribe.ui.view.wave_script import (
    CLEAR,
    FOLLOW,
    GRAB,
    MOVE,
    NAV_MOVE,
    NAV_PRESS,
    NUDGE,
    PRESS,
    RELEASE,
    SCROLL,
    ZOOM,
)

LANE_COLUMNS = 1600
LANE_HEIGHT = 100
NAV_COLUMNS = 1600
NAV_HEIGHT = 30
_LANE_EVENTS: dict[str, Apply] = {
    PRESS: edit_events.press,
    MOVE: edit_events.move,
    RELEASE: edit_events.release,
    GRAB: edit_events.grab,
    NUDGE: edit_events.nudge,
    CLEAR: edit_events.clear,
    ZOOM: edit_events.zoom,
    SCROLL: edit_events.scroll,
}
_STEADY = (MOVE, FOLLOW, SCROLL, ZOOM, NAV_MOVE)
"""Sent many times a second while a drag, a wheel or the audio goes on: a few are enough."""


class EditorLane:
    def __init__(
        self,
        editing: Editing,
        run_id: str,
        read: Callable[[str], npt.NDArray[np.float32]],
        changed: Callable[[str], None],
    ) -> None:
        self._e = editing
        self._run_id = run_id
        self._read = read
        self._changed = changed
        self._lane = StateWave(LANE_COLUMNS, LANE_HEIGHT)
        self._nav = StateWave(NAV_COLUMNS, NAV_HEIGHT)
        self._shape: npt.NDArray[np.float32] = np.zeros(0, dtype=np.float32)
        self._loudest: float | None = None
        self._drawn: tuple[float, float] | None = None

    def render(self) -> None:
        run_id = self._run_id
        self._ruler = ui.element("div").classes("ps-ruler").mark(f"ruler:{run_id}")
        self._box = self._lane.render(f"lane:{run_id}").classes("ps-edit-lane")
        with self._box:
            self._cursor = ui.element("div").classes("ps-cursor")
            ui.element("div").classes("ps-playhead")
            with ui.element("div").classes("ps-hover").style("display: none"):
                ui.element("span")
            self._handles = [
                ui.element("div")
                .classes("ps-handle")
                .props(f'tabindex=0 data-edge={edge} aria-label="{label}"')
                .mark(f"handle-{edge}:{run_id}")
                for edge, label in enumerate(("Start of the selection", "End of the selection"))
            ]
        for name, apply in _LANE_EVENTS.items():
            self._listen(self._box, name, apply)
        self._listen(self._box, FOLLOW, edit_events.follow)
        with ui.row().classes("items-center no-wrap gap-2 w-full"):
            icon_button("zoom_out", "Zoom out", partial(self.zoom, 2.0)).mark(f"zoom-out:{run_id}")
            nav = self._nav.render(f"nav:{run_id}").classes("ps-edit-nav")
            with nav, ui.element("div").classes("ps-nav-window") as self._window:
                ui.element("div").classes("ps-nav-grip start")
                ui.element("div").classes("ps-nav-grip end")
            self._listen(nav, NAV_PRESS, edit_events.nav_press)
            self._listen(nav, NAV_MOVE, edit_events.nav_move)
            icon_button("zoom_in", "Zoom in", partial(self.zoom, 0.5)).mark(f"zoom-in:{run_id}")
            text_button("Fit", self.fit).mark(f"fit:{run_id}")
        self._unreadable = ui.label("").classes("text-xs ps-error").mark(f"wave-message:{run_id}")
        ui.timer(0, self._load, once=True)

    def _listen(self, element: ui.element, name: str, apply: Apply) -> None:
        element.on(
            name,
            partial(self._apply, name, apply),
            js_handler="(e) => emit(e.detail)",
            throttle=0.03 if name in _STEADY else 0.0,
        )

    def _apply(self, name: str, apply: Apply, event: GenericEventArguments) -> None:
        if apply(self._e, event.args):
            self.show()
            self._changed(name)

    async def _load(self) -> None:
        try:
            shape = await run.io_bound(self._read, self._run_id)
        except USER_ERRORS as error:
            self._unreadable.set_text(f"The wave cannot be shown: {error}")
            return
        self._shape = shape
        self._loudest = float(shape.max()) if len(shape) else None
        whole = view_columns(shape, 0.0, self._e.duration_s, width=NAV_COLUMNS)
        self._nav.draw(whole, loudest=self._loudest)
        self._drawn = None
        self.show()

    def zoom(self, factor: float) -> None:
        window, selected = self._e.window, self._e.selection.selected
        middle = (window.start_s + window.end_s) / 2 if selected is None else sum(selected) / 2
        span = (window.end_s - window.start_s) * factor
        window.show(middle - span / 2, middle + span / 2)
        self.show()
        self._changed(ZOOM)

    def fit(self) -> None:
        self._e.window.fit()
        self.show()
        self._changed(ZOOM)

    def show(self) -> None:
        window, selection, cuts = self._e.window, self._e.selection, self._e.draft.cuts
        start, end = window.start_s, window.end_s
        if self._drawn != (start, end):
            self._drawn = (start, end)
            peaks = view_columns(self._shape, start, end, width=LANE_COLUMNS)
            self._lane.draw(peaks, loudest=self._loudest)
            self._rule(start, end)
        self._lane.mark(segments(cuts, selection.selected, start, end), start, end)
        whole = self._e.duration_s
        self._nav.mark(segments(cuts, selection.selected, 0.0, whole), 0.0, whole)
        self._box.props(f"data-start={start:.3f} data-end={end:.3f}")
        _place(self._cursor, None if selection.selected else selection.cursor, window)
        for handle, at in zip(self._handles, selection.selected or (None, None), strict=True):
            _place(handle, at, window)
        left, width = 100 * start / whole, 100 * (end - start) / whole
        self._window.style(f"left: {left:.3f}%; width: {width:.3f}%")

    def _rule(self, start: float, end: float) -> None:
        self._ruler.clear()
        with self._ruler:
            for tick in ruler_ticks(start, end):
                ui.label(format_tenths(tick).removesuffix(".0")).classes("ps-tick").style(
                    f"left: {100 * (tick - start) / (end - start):.3f}%"
                )


def _place(element: ui.element, at_s: float | None, window: Window) -> None:
    inside = at_s is not None and window.start_s <= at_s <= window.end_s
    if at_s is None or not inside:
        element.style("display: none")
        return
    element.style(f"display: block; left: {100 * window.fraction(at_s):.3f}%")
