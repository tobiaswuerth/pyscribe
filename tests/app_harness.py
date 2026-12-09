"""Helpers the app tests share."""

import asyncio
import logging
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import FakeBackend, make_device

from pyscribe import app as app_module
from pyscribe.app import main
from pyscribe.domain.devices import DeviceKind
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.ports import Clipboard, Dialogs

MIC = make_device("Mic A", DeviceKind.INPUT, 1000)
Root = Callable[[], Coroutine[object, None, None]]
"""The coroutine function PyScribe hands `ui.run` to draw the page."""


@dataclass
class Launch:
    """PyScribe started without a web server: records what it asked NiceGUI to do."""

    settings: Path
    runs: list[tuple[Root, dict[str, object]]] = field(default_factory=list)
    shutdown_handlers: list[Callable[[], None]] = field(default_factory=list)
    middleware: list[type] = field(default_factory=list)
    pages: list[tuple[AppController, Dialogs, Clipboard]] = field(default_factory=list)
    rendered: int = 0
    backend: FakeBackend = field(default_factory=lambda: FakeBackend(devices=[MIC]))
    busy_ports: set[int] = field(default_factory=set)
    asked_ports: list[int] = field(default_factory=list)

    def start(self, *args: str) -> dict[str, object]:
        main(["--settings", str(self.settings), *args])
        root, options = self.runs[-1]
        asyncio.run(root())
        return options

    @property
    def controller(self) -> AppController:
        return self.pages[-1][0]


@contextmanager
def launched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Launch]:
    settings = tmp_path / "settings.json"
    (tmp_path / "runs").mkdir()
    SettingsStore(settings).save(Settings(save_dir=tmp_path / "runs"))
    started = Launch(settings)

    def run(root: Root, **options: object) -> None:
        started.runs.append((root, options))

    class RecordingPage:
        def __init__(
            self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard
        ) -> None:
            started.pages.append((controller, dialogs, clipboard))

        async def render(self) -> None:
            started.rendered += 1

    def port_is_free(port: int) -> bool:
        started.asked_ports.append(port)
        return port not in started.busy_ports

    monkeypatch.setattr(app_module, "default_backend", lambda: started.backend)
    monkeypatch.setattr(app_module, "port_is_free", port_is_free)
    monkeypatch.setattr(app_module, "ui", SimpleNamespace(run=run))

    def add_middleware(middleware: type, **_options: object) -> None:
        started.middleware.append(middleware)

    monkeypatch.setattr(
        app_module,
        "app",
        SimpleNamespace(
            on_shutdown=started.shutdown_handlers.append, add_middleware=add_middleware
        ),
    )
    monkeypatch.setattr(app_module, "Page", RecordingPage)
    yield started
    for handler in started.shutdown_handlers:
        handler()


@contextmanager
def log_into(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(app_module, "default_log_path", lambda: tmp_path / "pyscribe.log")
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in [h for h in root.handlers if h not in handlers]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)
