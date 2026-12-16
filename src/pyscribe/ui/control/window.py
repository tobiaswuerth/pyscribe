from dataclasses import dataclass

from pyscribe.storage.settings import WindowState
from pyscribe.ui.control.state import SettingsKeeper

FIRST_WINDOW = WindowState(width=1360, height=900)
"""Both side panels at their widths and the five steps take 1300 px; the rest is the frame."""


@dataclass(frozen=True, slots=True)
class Area:
    x: int
    y: int
    width: int
    height: int


class WindowKeeper:
    def __init__(self, settings: SettingsKeeper) -> None:
        self._settings = settings
        stored = settings.current.window or FIRST_WINDOW
        self._size = (stored.width, stored.height)
        self._maximized = stored.maximized
        self._minimized = False
        self._seen = False

    @property
    def state(self) -> WindowState:
        width, height = self._size
        return WindowState(width=width, height=height, maximized=self._maximized)

    def resized(self, width: int, height: int) -> None:
        if width < 1 or height < 1:
            return  # a window going to the taskbar may report no size at all
        self._seen = True
        if not (self._maximized or self._minimized):
            self._size = (width, height)

    def maximized(self) -> None:
        self._seen = True
        self._maximized, self._minimized = True, False

    def minimized(self) -> None:
        self._seen = True
        self._minimized = True

    def restored(self) -> None:
        self._seen = True
        self._maximized = self._minimized = False

    def keep(self) -> None:
        if self._seen and self.state != self._settings.current.window:
            self._settings.update(window=self.state)

    def placed_on(self, screen: Area) -> Area | None:
        width, height = self._size
        if self._maximized or (width <= screen.width and height <= screen.height):
            return None
        width, height = min(width, screen.width), min(height, screen.height)
        return Area(
            x=screen.x + (screen.width - width) // 2,
            y=screen.y + (screen.height - height) // 2,
            width=width,
            height=height,
        )
