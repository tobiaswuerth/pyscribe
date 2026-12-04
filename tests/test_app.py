import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes import FakeBackend, make_device
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pyscribe import app as app_module
from pyscribe.app import local_now, main
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.storage.instance import hold_instance_lock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.controller import AppController
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.ports import Clipboard, Dialogs
from pyscribe.ui.security import ContentSecurityPolicy

MIC = make_device("Mic A", DeviceKind.INPUT, 1000)


def test_second_instance_exits_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = tmp_path / "settings.json"

    with hold_instance_lock(settings), pytest.raises(SystemExit) as exited:
        main(["--settings", str(settings)])

    assert exited.value.code == 1
    assert "already running" in capsys.readouterr().err


def test_damaged_settings_exit_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text("{broken", encoding="utf-8")

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(settings)])

    assert exited.value.code == 1
    error = capsys.readouterr().err
    assert str(settings) in error
    assert "delete it" in error


@dataclass
class Launch:
    """PyScribe started without a web server: records what it asked NiceGUI to do."""

    settings: Path
    runs: list[tuple[Callable[[], None], dict[str, object]]] = field(default_factory=list)
    shutdown_handlers: list[Callable[[], None]] = field(default_factory=list)
    middleware: list[type] = field(default_factory=list)
    pages: list[tuple[AppController, Dialogs, Clipboard]] = field(default_factory=list)
    rendered: int = 0

    def start(self, *args: str) -> dict[str, object]:
        main(["--settings", str(self.settings), *args])
        root, options = self.runs[-1]
        root()
        return options

    @property
    def controller(self) -> AppController:
        return self.pages[-1][0]


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Launch]:
    settings = tmp_path / "settings.json"
    (tmp_path / "runs").mkdir()
    SettingsStore(settings).save(Settings(save_dir=tmp_path / "runs"))
    started = Launch(settings)

    def run(root: Callable[[], None], **options: object) -> None:
        started.runs.append((root, options))

    class RecordingPage:
        def __init__(
            self, controller: AppController, dialogs: Dialogs, clipboard: Clipboard
        ) -> None:
            started.pages.append((controller, dialogs, clipboard))

        def render(self) -> None:
            started.rendered += 1

    backend = FakeBackend(devices=[MIC])
    monkeypatch.setattr(app_module, "default_backend", lambda: backend)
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


@pytest.mark.parametrize("mode", ["window", "browser", "server"])
def test_every_mode_serves_this_computer_only_and_no_remote_images(
    launch: Launch, mode: str
) -> None:
    launch.start("--mode", mode)

    assert set(launch.middleware) == {ContentSecurityPolicy, TrustedHostMiddleware}


def test_the_local_clock_is_now_with_its_utc_offset() -> None:
    now = local_now()

    assert now.utcoffset() is not None
    assert abs(now - datetime.now(UTC)) < timedelta(minutes=1)


def test_window_mode_opens_a_native_window_with_native_dialogs(launch: Launch) -> None:
    options = launch.start()

    assert options["native"] is True
    assert options["show"] is True
    assert options["window_size"] == (1280, 900)
    assert options["host"] == "127.0.0.1"
    assert options["port"] is None
    _controller, dialogs, clipboard = launch.pages[-1]
    assert isinstance(dialogs, NativeDialogs)
    assert isinstance(clipboard, BrowserClipboard)
    assert launch.rendered == 1


def test_browser_mode_opens_the_browser_with_typed_path_dialogs(launch: Launch) -> None:
    options = launch.start("--mode", "browser", "--port", "8123")

    assert (options["native"], options["show"], options["window_size"]) == (False, True, None)
    assert options["port"] == 8123
    assert isinstance(launch.pages[-1][1], TypedPathDialogs)


def test_server_mode_serves_without_opening_anything(launch: Launch) -> None:
    options = launch.start("--mode", "server")

    assert (options["native"], options["show"]) == (False, False)
    assert isinstance(launch.pages[-1][1], TypedPathDialogs)


def test_the_page_gets_the_controller_of_the_saved_settings(launch: Launch, tmp_path: Path) -> None:
    launch.start()

    assert launch.controller.save_dir == tmp_path / "runs"
    assert [d.id for d in launch.controller.devices] == [MIC.id]


def test_closing_the_app_saves_the_recording(launch: Launch) -> None:
    launch.start()
    launch.controller.toggle_device(MIC.id)
    run_id = launch.controller.start_recording()
    [shutdown] = launch.shutdown_handlers

    shutdown()

    [saved] = launch.controller.runs()
    assert launch.controller.recorder_status().run_id is None
    assert saved.id == run_id
    assert saved.info is not None
    assert saved.info.state is RecordingState.COMPLETE
    launch.shutdown_handlers.clear()  # already shut down


def test_a_recording_a_crash_cut_off_is_recovered_on_start(
    launch: Launch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path / "runs")
    run_id, _ = store.create_run_dir(datetime(2026, 11, 26, 9, 30, tzinfo=UTC))
    store.save_info(
        RunInfo(
            id=run_id,
            created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
            duration_s=0,
            state=RecordingState.RECORDING,
            tracks=(),
        )
    )

    with caplog.at_level(logging.WARNING, logger="pyscribe.app"):
        launch.start()

    assert store.load_info(run_id).state is RecordingState.INTERRUPTED
    assert f"Recording {run_id} was interrupted" in caplog.text
