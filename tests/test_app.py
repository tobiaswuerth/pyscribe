import asyncio
import json
import logging
import re
import socket
from collections.abc import Callable, Coroutine, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import platformdirs
import pytest
from fakes import FakeBackend, make_device
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pyscribe import app as app_module
from pyscribe.app import local_now, main
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.storage.instance import AlreadyRunningError, hold_folder_lock, hold_instance_lock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.summary.claude_cli import SummaryError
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


def test_a_second_pyscribe_on_the_same_save_folder_exits_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Even with its own settings file: it would mark the first one's work as interrupted."""
    runs = tmp_path / "runs"
    SettingsStore(tmp_path / "other.json").save(Settings(save_dir=runs))

    with hold_folder_lock(runs), pytest.raises(SystemExit) as exited:
        main(["--settings", str(tmp_path / "other.json")])

    assert exited.value.code == 1
    assert f"Another PyScribe already uses the folder {runs}" in capsys.readouterr().err


@dataclass
class Launch:
    """PyScribe started without a web server: records what it asked NiceGUI to do."""

    settings: Path
    runs: list[tuple[Callable[[], Coroutine[Any, Any, None]], dict[str, object]]] = field(
        default_factory=list
    )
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


@pytest.fixture
def launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Launch]:
    settings = tmp_path / "settings.json"
    (tmp_path / "runs").mkdir()
    SettingsStore(settings).save(Settings(save_dir=tmp_path / "runs"))
    started = Launch(settings)

    def run(root: Callable[[], Coroutine[Any, Any, None]], **options: object) -> None:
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
    assert launch.asked_ports == [8123]
    assert isinstance(launch.pages[-1][1], TypedPathDialogs)


def test_server_mode_serves_without_opening_anything(launch: Launch) -> None:
    options = launch.start("--mode", "server")

    assert (options["native"], options["show"]) == (False, False)
    assert isinstance(launch.pages[-1][1], TypedPathDialogs)


@pytest.mark.parametrize("mode", ["browser", "server"])
def test_the_web_modes_serve_on_port_8080_unless_told_otherwise(launch: Launch, mode: str) -> None:
    options = launch.start("--mode", mode)

    assert options["port"] == 8080
    assert launch.asked_ports == [8080]


def test_the_lowest_port_number_is_accepted(launch: Launch) -> None:
    options = launch.start("--mode", "server", "--port", "1")

    assert options["port"] == 1


def test_window_mode_asks_for_no_port(launch: Launch) -> None:
    launch.start()

    assert launch.asked_ports == []


@pytest.mark.parametrize("port", ["0", "70000", "-5", "http", "8080.5"])
def test_a_port_out_of_range_is_an_argument_error(
    launch: Launch, capsys: pytest.CaptureFixture[str], port: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(launch.settings), "--mode", "server", "--port", port])

    assert exited.value.code == 2
    assert "must be a number from 1 to 65535" in capsys.readouterr().err
    assert launch.runs == []


def test_the_port_is_refused_in_window_mode_where_it_would_be_ignored(
    launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(launch.settings), "--port", "8123"])

    assert exited.value.code == 2
    assert "--port only applies with --mode browser or --mode server" in capsys.readouterr().err
    assert launch.runs == []


def test_a_busy_port_is_named_before_anything_starts(
    launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    launch.busy_ports.add(8123)

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(launch.settings), "--mode", "server", "--port", "8123"])

    assert exited.value.code == 1
    error = capsys.readouterr().err
    assert "Port 8123 is already in use" in error
    assert "--port" in error
    assert launch.runs == []
    assert launch.shutdown_handlers == []


def test_a_busy_default_port_says_how_to_choose_another(
    launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    launch.busy_ports.add(8080)

    with pytest.raises(SystemExit):
        main(["--settings", str(launch.settings), "--mode", "browser"])

    assert "Port 8080 is already in use. Choose another one with --port" in capsys.readouterr().err


def test_a_port_is_free_until_something_listens_on_it() -> None:
    with socket.create_server(("127.0.0.1", 0)) as listening:
        port = int(listening.getsockname()[1])

        assert not app_module.port_is_free(port)

    assert app_module.port_is_free(port)


def test_the_help_states_the_default_port_and_where_it_applies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--help"])

    assert exited.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--port PORT" in help_text
    assert "Port for --mode browser and --mode server (default: 8080)" in help_text
    assert re.search(
        r"--settings SETTINGS Settings file to use \(default: .*settings\.json\)", help_text
    )


def test_the_app_starts_and_shows_the_problem_when_the_sound_server_is_down(
    launch: Launch,
) -> None:
    launch.backend.list_error = OSError("sound server is down")

    launch.start()

    assert launch.rendered == 1
    assert launch.controller.device_error == "sound server is down"
    assert launch.controller.devices == []


def test_the_page_gets_the_controller_of_the_saved_settings(launch: Launch, tmp_path: Path) -> None:
    launch.start()

    assert launch.controller.save_dir == tmp_path / "runs"
    assert [d.id for d in launch.controller.devices] == [MIC.id]


def test_the_first_start_chooses_the_device_this_computer_can_use(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    launch.settings.write_text(json.dumps({"save_dir": str(launch.settings.parent / "runs")}))
    monkeypatch.setattr(app_module, "default_device", lambda: ComputeDevice.CPU)

    launch.start()

    assert launch.controller.transcription.options.device is ComputeDevice.CPU


def test_a_stored_device_is_kept(launch: Launch, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_module, "default_device", lambda: ComputeDevice.CPU)

    launch.start()

    assert launch.controller.transcription.options.device is ComputeDevice.CUDA


def test_closing_the_app_frees_the_save_folder(launch: Launch) -> None:
    launch.start()
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock(launch.controller.save_dir)

    for handler in launch.shutdown_handlers:
        handler()

    hold_folder_lock(launch.controller.save_dir).close()


def test_closing_the_app_ends_a_running_summary(launch: Launch) -> None:
    launch.start()
    [shutdown] = launch.shutdown_handlers

    shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        launch.controller._s.summarizer.summarize(
            "[00:00:01] Speaker 1: Hallo", "haiku", language="German"
        )
    launch.shutdown_handlers.clear()  # already shut down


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


@pytest.mark.parametrize("mode", ["browser", "server"])
def test_the_web_modes_say_where_they_serve_and_how_to_stop(
    launch: Launch, caplog: pytest.LogCaptureFixture, mode: str
) -> None:
    with caplog.at_level(logging.INFO, logger=app_module.__name__):
        launch.start("--mode", mode, "--port", "8123")

    assert "PyScribe serves http://127.0.0.1:8123 (Ctrl+C stops it)" in caplog.text


def test_window_mode_names_no_address(launch: Launch, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=app_module.__name__):
        launch.start()

    assert "serves" not in caplog.text


REAL_LOG_PATH = app_module.default_log_path
"""The function as shipped; the tests write their log into their tmp_path instead."""


@pytest.fixture(autouse=True)
def _log_into_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(app_module, "default_log_path", lambda: tmp_path / "pyscribe.log")
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in [h for h in root.handlers if h not in handlers]:
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)


def test_the_messages_are_also_written_to_a_log_file_in_the_log_folder(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "pyscribe.log"

    app_module.configure_logging(log_file)
    logging.getLogger("pyscribe.test").warning("Something went wrong for Anna")

    assert "WARNING pyscribe.test: Something went wrong for Anna" in log_file.read_text("utf-8")


def test_the_log_file_has_a_size_limit_and_a_place_in_the_platform_log_folder() -> None:
    app_module.configure_logging(app_module.default_log_path())

    [handler] = [h for h in logging.getLogger().handlers if h.get_name() == app_module.LOG_HANDLER]
    assert isinstance(handler, RotatingFileHandler)
    assert (handler.maxBytes, handler.backupCount) == (1_000_000, 3)
    assert REAL_LOG_PATH() == (
        platformdirs.user_log_path("PyScribe", appauthor=False) / "pyscribe.log"
    )


def test_configuring_the_log_twice_does_not_write_every_line_twice(tmp_path: Path) -> None:
    log_file = tmp_path / "pyscribe.log"

    app_module.configure_logging(log_file)
    app_module.configure_logging(log_file)
    logging.getLogger("pyscribe.test").warning("Once")

    assert log_file.read_text("utf-8").count("Once") == 1


def test_a_log_folder_that_cannot_be_created_does_not_stop_the_app(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        app_module.configure_logging(blocker / "pyscribe.log")

    assert "Messages are not written to" in caplog.text
    assert not [h for h in logging.getLogger().handlers if h.get_name() == app_module.LOG_HANDLER]


def test_the_chatter_of_worker_polling_stays_out_of_the_log() -> None:
    app_module.configure_logging(app_module.default_log_path())

    assert logging.getLogger("httpx2").level == logging.WARNING
