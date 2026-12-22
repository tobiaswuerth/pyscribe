import asyncio
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Unpack

import platformdirs
import pytest
from fakes import FakeBackend, FakeClock
from nicegui.events import NativeEventArguments
from samples import MIC
from starlette.applications import Starlette

from pyscribe.app import Outside, Rendering, Root, UiOptions, WindowHandler, main
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.engine.hardware import default_device
from pyscribe.jobs.workers import WorkerRunner
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.ports import Clipboard, Dialogs, WindowPlacing
from pyscribe.ui.security import protect


@dataclass
class Launch:
    settings: Path
    runs: list[tuple[Root, UiOptions]] = field(default_factory=list)
    shutdown_handlers: list[Callable[[], None]] = field(default_factory=list)
    web: Starlette = field(default_factory=Starlette)
    pages: list[tuple[AppController, Dialogs, Clipboard]] = field(default_factory=list)
    rendered: int = 0
    backend: FakeBackend = field(default_factory=lambda: FakeBackend(devices=[MIC]))
    device: ComputeDevice | None = None
    busy_ports: set[int] = field(default_factory=set)
    asked_ports: list[int] = field(default_factory=list)
    platform: str = "win32"
    window_icons: list[str] = field(default_factory=list)
    worker_runner: WorkerRunner = field(default=lambda _settings: None)
    window_events: dict[str, list[WindowHandler]] = field(default_factory=dict)
    maximized_starts: int = 0
    windows_ending_with_the_app: int = 0
    placings: list[WindowPlacing | None] = field(default_factory=list)

    def main(self, *args: str) -> None:
        main(["--settings", str(self.settings), *args], outside=self._outside())

    def start(self, *args: str) -> UiOptions:
        self.main(*args)
        root, options = self.runs[-1]
        asyncio.run(root())
        return options

    def window_event(self, name: str, args: dict[str, int]) -> None:
        for handler in self.window_events.get(name, []):
            handler(NativeEventArguments(type=name, args=args))

    def shut_down(self) -> None:
        for handler in self.shutdown_handlers:
            handler()
        self.shutdown_handlers.clear()

    @property
    def controller(self) -> AppController:
        return self.pages[-1][0]

    @property
    def middleware(self) -> list[object]:
        return [m.cls for m in self.web.user_middleware]

    def _outside(self) -> Outside:
        def run(root: Root, **options: Unpack[UiOptions]) -> None:
            self.runs.append((root, options))

        def port_is_free(port: int) -> bool:
            self.asked_ports.append(port)
            return port not in self.busy_ports

        def page(
            controller: AppController,
            dialogs: Dialogs,
            clipboard: Clipboard,
            placing: WindowPlacing | None,
        ) -> Rendering:
            self.placings.append(placing)
            self.pages.append((controller, dialogs, clipboard))
            return _RecordingPage(self)

        def on_window(name: str, handler: WindowHandler) -> None:
            self.window_events.setdefault(name, []).append(handler)

        def open_maximized() -> None:
            self.maximized_starts += 1

        def end_window_with_app() -> None:
            self.windows_ending_with_the_app += 1

        return Outside(
            backend=lambda: self.backend,
            device=lambda: self.device or default_device(),
            port_is_free=port_is_free,
            page=page,
            run=run,
            on_shutdown=self.shutdown_handlers.append,
            protect=lambda: protect(self.web),
            clock=FakeClock,
            platform=self.platform,
            window_icon=self.window_icons.append,
            worker_runner=self.worker_runner,
            on_window=on_window,
            open_maximized=open_maximized,
            end_window_with_app=end_window_with_app,
        )


class _RecordingPage:
    def __init__(self, started: Launch) -> None:
        self._started = started

    async def render(self) -> None:
        self._started.rendered += 1


@contextmanager
def launched(tmp_path: Path) -> Iterator[Launch]:
    settings = tmp_path / "settings.json"
    (tmp_path / "runs").mkdir()
    SettingsStore(settings).save(Settings(save_dir=tmp_path / "runs"))
    started = Launch(settings)
    try:
        yield started
    finally:
        for handler in started.shutdown_handlers:
            handler()


@contextmanager
def log_into(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def log_folder(*_args: object, **_options: object) -> Path:
        return tmp_path

    monkeypatch.setattr(platformdirs, "user_log_path", log_folder)
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    requests = logging.getLogger("httpx2")
    requests_level = requests.level
    try:
        yield
    finally:
        for handler in [h for h in root.handlers if h not in handlers]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)
        requests.setLevel(requests_level)
        logging.captureWarnings(capture=False)  # else a later configure_logging captures none
