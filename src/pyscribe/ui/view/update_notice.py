from functools import partial

from nicegui import background_tasks, run, ui

from pyscribe.ui.view.elements import icon_button, text_button
from pyscribe.ui.view.window import Window

RELEASE_PAGE = "https://github.com/tobiaswuerth/pyscribe/releases/tag/v{version}"
HOW_TO_UPDATE = "Close PyScribe, then run your install line again with --upgrade."


class UpdateNotice:
    def __init__(self, w: Window) -> None:
        self._w = w
        self._shown: str | None = None

    @ui.refreshable_method
    def render(self) -> None:
        version = self._shown = self._w.c.updates.available()
        if version is None:
            return
        with ui.column().classes("ps-update w-full gap-1").mark("update-notice"):
            with ui.row().classes("items-center no-wrap w-full gap-1.5"):
                ui.icon("arrow_circle_up").classes("ps-accent text-lg")
                ui.label(f"PyScribe {version} is available").classes("flex-1 font-semibold")
                icon_button("close", "Hide until the next version", self.dismiss).mark(
                    "update-dismiss"
                )
            ui.label(HOW_TO_UPDATE).classes("text-xs ps-muted")
            page = RELEASE_PAGE.format(version=version)
            text_button("What's new", partial(self._w.dialogs.open_page, page)).mark("update-notes")

    def dismiss(self) -> None:
        self._w.feedback.ok(self._w.c.updates.dismiss)
        _ = self.render.refresh()

    def check(self) -> None:
        updates = self._w.c.updates
        if updates.claim():
            _ = background_tasks.create(run.io_bound(updates.check), name="pyscribe-update-check")
        if updates.available() != self._shown:  # also once it is hidden or the check turned off
            _ = self.render.refresh()
