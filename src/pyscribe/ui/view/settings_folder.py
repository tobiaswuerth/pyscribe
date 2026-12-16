from collections.abc import Awaitable, Callable

from nicegui import ui

from pyscribe.domain.devices import RecorderState
from pyscribe.ui.view.elements import text_button
from pyscribe.ui.view.settings_layout import setting
from pyscribe.ui.view.window import Window

LTR_MARK = "\u200e"


class RecordingsFolder:
    def __init__(
        self, w: Window, redraw: Callable[[], object], relist: Callable[[], Awaitable[None]]
    ) -> None:
        self._w = w
        self._redraw = redraw
        self._relist = relist

    def render(self) -> None:
        c = self._w.c
        folder = c.folder.path
        with setting(
            "Recordings folder",
            tip="Each recording keeps its audio, its transcript and its notes in a folder of its "
            "own in here.",
        ):
            # rtl keeps the end of a long path visible; the marks keep its slashes and brackets
            # in place, which right-to-left text would move to the other end.
            ui.label(LTR_MARK + str(folder) + LTR_MARK).classes(
                "ps-link text-xs ps-muted ellipsis min-w-0 max-w-[260px]"
            ).style("direction: rtl; text-align: left").props("role=link tabindex=0").on(
                "click", self.show
            ).on("keydown.enter", self.show).tooltip(f"Open {folder}").mark("save-dir")
            text_button("Change\u2026", self.browse).mark("browse").set_enabled(
                c.recording.status().state is RecorderState.IDLE
            )

    def show(self) -> None:
        folder = self._w.c.folder.path
        self._w.feedback.guard(lambda: self._w.dialogs.show_folder(folder))

    async def browse(self) -> None:
        c = self._w.c
        folder = await self._w.dialogs.pick_folder(c.folder.path, "Folder for recordings")
        if folder is not None:
            self._w.feedback.guard(lambda: c.folder.change(folder))
            self._redraw()
            await self._relist()
