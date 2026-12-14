# The window is served to this computer alone (app.HOST), so the system here is the user's.

import subprocess
import sys
from importlib import import_module
from pathlib import Path
from typing import Protocol

OPEN_TIMEOUT_S = 10.0
"""open and xdg-open hand the target over and return at once; one that hangs is reported."""


class _Done(Protocol):
    @property
    def returncode(self) -> int: ...


class Run(Protocol):
    def __call__(self, args: list[str], *, timeout: float) -> _Done: ...


class _Shell(Protocol):
    def startfile(self, path: str) -> None: ...


class SystemOpener:
    def __init__(
        self,
        *,
        platform: str = sys.platform,
        run: Run = subprocess.run,
        shell: _Shell | None = None,
    ) -> None:
        self._platform = platform
        self._run = run
        self._shell = shell

    def show_folder(self, folder: Path) -> None:
        # Absolute, so that no folder name reaches the opener as one of its options.
        self._open(str(folder.resolve()))

    def open_page(self, url: str) -> None:
        self._open(url)

    def _open(self, target: str) -> None:
        if self._platform == "win32":
            shell: _Shell = self._shell or import_module("os")
            shell.startfile(target)
            return
        command = "open" if self._platform == "darwin" else "xdg-open"
        try:
            done = self._run([command, target], timeout=OPEN_TIMEOUT_S)
        except subprocess.TimeoutExpired as error:
            msg = f"Could not open {target}: {error}"
            raise OSError(msg) from error
        if done.returncode:
            msg = f"Could not open {target}: {command} ended with exit code {done.returncode}."
            raise OSError(msg)
