from collections.abc import Callable

from nicegui import ui

from pyscribe.ui.view.controls import RecorderControls
from pyscribe.ui.view.devices import DevicesPane
from pyscribe.ui.view.elements import RECORDER_ICON, icon_button
from pyscribe.ui.view.main_area import MainArea
from pyscribe.ui.view.update_notice import UpdateNotice
from pyscribe.ui.view.window import Window


class RecorderPanel:
    def __init__(
        self,
        w: Window,
        controls: RecorderControls,
        devices: DevicesPane,
        main: MainArea,
        collapse: Callable[[], None],
    ) -> None:
        self._w = w
        self._controls = controls
        self._devices = devices
        self._main = main
        self._collapse = collapse
        self.updates = UpdateNotice(w)

    def render(self) -> None:
        with ui.element("div").classes("ps-panel-head"):
            ui.label("Recorder").classes("ps-panel-title")
            ui.space()
            icon_button(RECORDER_ICON, "Hide the recorder", self._collapse).mark(
                "collapse-recorder"
            )
        with ui.column().classes("w-full flex-1 min-h-0 overflow-auto px-3.5 pb-3 gap-0 no-wrap"):
            with ui.column().classes("w-full gap-0 pb-6"):
                self._controls.render()
            self._devices.render()
        with ui.element("div").classes("ps-panel-foot"):
            self.updates.render()
            self.settings_row()

    def rail(self) -> None:
        with ui.element("div").classes("ps-rail"):
            icon_button(RECORDER_ICON, "Show the recorder", self._collapse).mark("expand-recorder")
            self._controls.render_rail()
            ui.space()
            icon_button("settings", "Settings", self._main.toggle_settings).mark("rail-settings")

    @ui.refreshable_method
    def settings_row(self) -> None:
        button = ui.button(
            "Settings", icon="settings", on_click=self._main.toggle_settings, color=None
        ).props("unelevated no-caps align=left")
        shown = " ps-on-view" if self._main.settings_open else ""
        button.classes("ps-row" + shown).mark("settings")
        if not self._w.c.speakers.setup().speakers_ready:
            with button:
                ui.space()
                ui.label("Setup needed").classes("text-xs font-semibold ps-warning").mark(
                    "setup-needed"
                ).tooltip("Speaker separation needs a Hugging Face token")
