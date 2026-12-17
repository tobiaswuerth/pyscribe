from collections.abc import Callable

from nicegui import ui

from pyscribe.ui.view.detail import Detail
from pyscribe.ui.view.settings import SettingsView


class MainArea:
    def __init__(
        self, detail: Detail, settings: SettingsView, switched: Callable[[], object]
    ) -> None:
        self._detail = detail
        self._settings = settings
        self._switched = switched
        self.settings_open = False

    def render(self) -> None:
        with ui.element("div").classes("ps-main w-full"):
            run = ui.column().classes("w-full min-h-full gap-0 px-9 pt-7 pb-10")
            with run.mark("run-page") as self._run:
                self._detail.heading()
                self._detail.render()
            with ui.column().classes("w-full gap-0 px-9 pt-7 pb-10") as self._options:
                self._settings.render()
            self._options.set_visibility(False)

    def toggle_settings(self) -> None:
        if self.settings_open:
            self.close_settings()
            return
        _ = self._settings.content.refresh()
        self._show(settings=True)

    def close_settings(self) -> None:
        if not self.settings_open:
            return
        self._settings.left()
        self._show(settings=False)
        self._detail.redraw()

    def _show(self, *, settings: bool) -> None:
        self.settings_open = settings
        self._run.set_visibility(not settings)
        self._options.set_visibility(settings)
        self._switched()
