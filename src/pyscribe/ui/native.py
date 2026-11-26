"""Native-window implementations of the desktop ports (pywebview dialogs, browser clipboard)."""

from pathlib import Path

import webview
from nicegui import app, ui
from nicegui.native import WindowProxy

from pyscribe.ui.ports import AUDIO_FILE_TYPES


def _window() -> WindowProxy:
    window = app.native.main_window
    if window is None:
        msg = "The native window is not open; start PyScribe without --browser to use dialogs."
        raise RuntimeError(msg)
    return window


class NativeDialogs:
    async def pick_folder(self, start: Path) -> Path | None:
        chosen = await _window().create_file_dialog(webview.FileDialog.FOLDER, directory=str(start))
        return Path(chosen[0]) if chosen else None

    async def pick_audio_file(self) -> Path | None:
        chosen = await _window().create_file_dialog(
            webview.FileDialog.OPEN, file_types=AUDIO_FILE_TYPES
        )
        return Path(chosen[0]) if chosen else None


class BrowserClipboard:
    def copy(self, text: str) -> None:
        ui.clipboard.write(text)
