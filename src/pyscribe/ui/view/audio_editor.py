from collections.abc import Awaitable, Callable
from functools import partial

from nicegui import run, ui

from pyscribe.domain.cut_edit import CutDraft, format_tenths
from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.view.edit_events import Editing
from pyscribe.ui.view.editor_lane import EditorLane
from pyscribe.ui.view.editor_playback import EditorPlayback
from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.feedback import USER_ERRORS
from pyscribe.ui.view.wave_script import CLEAR, EDITING, NUDGE, RELEASE
from pyscribe.ui.view.window import Window

HINT = (
    "Drag to select, or click, then Shift-click. Drag an edge, or click it and use \u2190 \u2192. "
    "Double-click clears. Wheel scrolls, Ctrl+wheel zooms."
)
_PLACED = (RELEASE, NUDGE, CLEAR)
"""Where playback starts again: a selection or the cursor once placed, not while it is dragged."""


class AudioEditor:
    def __init__(
        self, w: Window, run_id: str, duration_s: float, cuts: tuple[Cut, ...], title: str
    ) -> None:
        self._w = w
        self._run_id = run_id
        self._title = title
        self._e = Editing(duration_s, CutDraft(cuts, duration_s))
        self._lane = EditorLane(self._e, run_id, self._changed)
        self._playback = EditorPlayback(run_id)

    async def open(self) -> None:
        run_id = self._run_id
        # At page level: a redraw of the recording must not delete the editor and its changes.
        with ui.context.client.layout, ui.dialog().props("persistent") as self._dialog:
            card = ui.card().classes("ps-editor").mark(f"editor:{run_id}")
            card.on("keydown.esc", self.cancel)
            with card:
                self._render()
        _ = self._dialog.on("show", js_handler=f"() => {EDITING}()")
        _ = self._dialog.open()
        self._playback.skip(self._e.draft.cuts)
        self._lane.show()
        self._changed(CLEAR)
        playback = self._w.c.playback
        try:
            shape = await run.io_bound(lambda: playback.envelope(run_id))
        except USER_ERRORS as error:
            self._unreadable.set_text(f"The wave cannot be shown: {error}")
            return
        self._lane.draw(shape)

    def _render(self) -> None:
        run_id = self._run_id
        with ui.row().classes("items-center no-wrap w-full gap-2"):
            ui.label("Edit audio").classes("ps-panel-title")
            ui.label(f"{self._title} \u00b7 {format_duration(self._e.duration_s)}").classes(
                "text-xs ps-muted"
            )
            ui.space()
            icon_button("close", "Close", self.cancel).mark(f"close-editor:{run_id}")
        self._lane.render()
        self._unreadable = ui.label("").classes("text-xs ps-error").mark(f"wave-message:{run_id}")
        with ui.row().classes("items-center w-full gap-2"):
            self._readout = ui.label("").classes("text-xs ps-muted").mark(f"readout:{run_id}")
            ui.space()
            for state in ("included", "selected", "excluded"):
                ui.label(state.capitalize()).classes(f"ps-swatch {state} text-xs ps-muted")
        with ui.row().classes("items-center w-full gap-2"):
            self._include = text_button(
                "Include", partial(self.mark, exclude=False), look="include"
            )
            self._include.props("icon=check").mark(f"include:{run_id}")
            self._exclude = text_button("Exclude", partial(self.mark, exclude=True), look="exclude")
            self._exclude.props("icon=content_cut").mark(f"exclude:{run_id}")
            self._unselect = text_button("Unselect", self.unselect).mark(f"unselect:{run_id}")
            ui.space()
            self._playback.render()
        self._playback.skipping()
        self._message = ui.label("").classes("text-xs ps-error").mark(f"edit-message:{run_id}")
        self.footer()

    @ui.refreshable_method
    def footer(self, *, asking: bool = False) -> None:
        run_id = self._run_id
        with ui.row().classes("ps-editor-foot items-end no-wrap w-full gap-3"):
            if asking:
                ui.label("Discard your changes to the audio?").classes("flex-1 text-[13px]")
                text_button("Keep editing", self.footer.refresh).mark(f"keep-editing:{run_id}")
                text_button("Discard", self._close, look="destroy").mark(f"discard:{run_id}")
                return
            ui.label(HINT).classes("flex-1 text-xs ps-muted")
            text_button("Cancel", self.cancel).mark(f"cancel-edit:{run_id}")
            text_button("Save", self.save, look="filled").mark(f"save-edit:{run_id}")

    def _changed(self, name: str) -> None:
        selection, window = self._e.selection, self._e.window
        selected, cursor = selection.selected, selection.cursor
        if selected is not None:
            length = format_tenths(selected[1] - selected[0])
            text = f"{format_tenths(selected[0])} \u2013 {format_tenths(selected[1])} \u00b7 "
            self._readout.set_text(f"{text}{length} selected, plays in a loop")
        elif cursor is not None:
            self._readout.set_text(f"Cursor at {format_tenths(cursor)}")
        else:
            shown = f"{format_tenths(window.start_s)} \u2013 {format_tenths(window.end_s)}"
            self._readout.set_text(f"Showing {shown}")
        for button in (self._include, self._exclude, self._unselect):
            button.set_enabled(selected is not None)
        if name in _PLACED:
            start = cursor if selected is None else selected[0]
            self._playback.at(start, selected)

    def mark(self, *, exclude: bool) -> None:
        try:
            self._e.draft.mark(self._e.selection, exclude=exclude)
        except ValueError as error:
            self._message.set_text(str(error))
            return
        self._message.set_text("")
        self._playback.skip(self._e.draft.cuts)
        self.unselect()

    def unselect(self) -> None:
        self._e.selection.clear()
        self._lane.show()
        self._changed(CLEAR)

    def save(self) -> None:
        cuts, before = self._e.draft.cuts, self._e.draft.saved
        if self._w.feedback.ok(lambda: self._w.c.cuts.save(self._run_id, cuts, before=before)):
            self._close()

    def cancel(self) -> None:
        if self._e.draft.changed:
            _ = self.footer.refresh(asking=True)
        else:
            self._close()

    def _close(self) -> None:
        _ = self._dialog.close()
        self._dialog.delete()


def opener(
    w: Window,
    run_id: str,
    duration_s: float,
    cuts: Callable[[], tuple[Cut, ...]],
    title: Callable[[], str],
) -> Callable[[], Awaitable[None]]:
    return lambda: AudioEditor(w, run_id, duration_s, cuts(), title()).open()
