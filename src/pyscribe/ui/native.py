import json
from collections.abc import Awaitable
from pathlib import Path
from typing import Protocol

import webview
from nicegui import app, ui
from nicegui.native import WindowProxy

from pyscribe.ui.opener import SystemOpener
from pyscribe.ui.ports import AUDIO_FILE_TYPES

CLIPBOARD_TIMEOUT_S = 10


def _window() -> WindowProxy:
    window = app.native.main_window
    if window is None:
        msg = "The native window is not open; start PyScribe without --mode to use dialogs."
        raise RuntimeError(msg)
    return window


class NativeDialogs(SystemOpener):
    async def pick_folder(self, start: Path, title: str) -> Path | None:
        del title  # the system's folder dialog has a title of its own
        chosen = await _window().create_file_dialog(webview.FileDialog.FOLDER, directory=str(start))
        return Path(chosen[0]) if chosen else None

    async def pick_audio_file(self) -> Path | None:
        chosen = await _window().create_file_dialog(
            webview.FileDialog.OPEN, file_types=AUDIO_FILE_TYPES
        )
        return Path(chosen[0]) if chosen else None


class NativePlacing:
    def place(self, x: int, y: int, width: int, height: int) -> None:
        window = _window()
        window.resize(width, height)
        window.move(x, y)


class RunJavascript(Protocol):
    def __call__(self, code: str, *, timeout: float) -> Awaitable[object]: ...


class BrowserClipboard:
    def __init__(self, *, run_javascript: RunJavascript = ui.run_javascript) -> None:
        self._run_javascript = run_javascript

    async def copy(self, text: str) -> bool:
        # The browser may refuse to copy, for example outside of a click.
        script = (
            f"navigator.clipboard ? navigator.clipboard.writeText({json.dumps(text)})"
            ".then(() => true, () => false) : false"
        )
        try:
            return await self._run_javascript(script, timeout=CLIPBOARD_TIMEOUT_S) is True
        except TimeoutError:
            return False
