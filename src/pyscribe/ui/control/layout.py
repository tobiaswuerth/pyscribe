from typing import Literal

from pyscribe.storage.settings import PanelLayout, PanelState, Settings
from pyscribe.ui.control.state import SettingsKeeper

Panel = Literal["recordings", "recorder"]
PANEL_NARROWEST = 220
PANEL_WIDEST = 440


def _within(width: float) -> int:
    return min(PANEL_WIDEST, max(PANEL_NARROWEST, round(width)))


def _shown(state: PanelState) -> PanelState:
    return state.model_copy(update={"width": _within(state.width)})


class Layout:
    def __init__(self, settings: SettingsKeeper) -> None:
        self._settings = settings

    @property
    def current(self) -> PanelLayout:
        # A width edited by hand, or stored by a later version, is shown within today's limits.
        stored = self._settings.current.layout
        return PanelLayout(recordings=_shown(stored.recordings), recorder=_shown(stored.recorder))

    def panel(self, panel: Panel) -> PanelState:
        layout = self.current
        return layout.recordings if panel == "recordings" else layout.recorder

    def set_width(self, panel: Panel, width: float) -> None:
        self._change(panel, width=_within(width))

    def set_open(self, panel: Panel, *, is_open: bool) -> None:
        self._change(panel, open=is_open)

    def _change(self, panel: Panel, **update: object) -> None:
        def changed(now: Settings) -> dict[str, object]:
            side = now.layout.recordings if panel == "recordings" else now.layout.recorder
            return {"layout": now.layout.model_copy(update={panel: side.model_copy(update=update)})}

        self._settings.edit(changed)
