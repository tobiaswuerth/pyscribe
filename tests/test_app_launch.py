import re
import socket
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from app_harness import Launch, launched, log_into
from fake_core import ResumingRunner, ScriptedJob, stored_run
from hang_guards import wait_until
from nicegui import app
from repo_files import ROOT
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pyscribe import app as app_module
from pyscribe.app import ICON, WINDOW_ICON, Outside, local_now, main
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done
from pyscribe.jobs.runners import Resuming
from pyscribe.jobs.workers import worker_runner
from pyscribe.storage.instance import hold_folder_lock, hold_instance_lock
from pyscribe.storage.settings import Settings, SettingsStore, TranscriptionSettings
from pyscribe.ui.dialogs import TypedPathDialogs
from pyscribe.ui.native import BrowserClipboard, NativeDialogs
from pyscribe.ui.security import ContentSecurityPolicy
from tools import icon

NOW = datetime(2026, 12, 11, 15, tzinfo=UTC)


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


def test_a_save_folder_that_cannot_be_made_exits_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_folder = tmp_path / "a-file"
    not_a_folder.write_text("x", encoding="utf-8")
    SettingsStore(tmp_path / "settings.json").save(Settings(save_dir=not_a_folder / "runs"))

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(tmp_path / "settings.json")])

    assert exited.value.code == 1
    error = capsys.readouterr().err
    assert f"PyScribe cannot use its save folder {not_a_folder / 'runs'}" in error
    assert "Reconnect its drive" in error


def test_a_save_folder_no_system_can_name_exits_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    SettingsStore(tmp_path / "settings.json").save(Settings(save_dir=tmp_path / "a\x00b"))

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(tmp_path / "settings.json")])

    assert exited.value.code == 1
    assert "PyScribe cannot use its save folder" in capsys.readouterr().err


@pytest.mark.parametrize("settings", [".", "", str(Path.cwd().anchor)])
def test_settings_that_name_no_file_are_an_argument_error(
    settings: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--settings", settings])

    assert exited.value.code == 2
    assert "--settings: must name a file, such as settings.json" in capsys.readouterr().err


def test_settings_with_a_nul_are_an_argument_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--settings", "settings\0.json"])

    assert exited.value.code == 2
    assert "--settings: cannot hold a NUL character" in capsys.readouterr().err


@pytest.fixture
def launch(tmp_path: Path) -> Iterator[Launch]:
    with launched(tmp_path) as started:
        yield started


@pytest.mark.parametrize("mode", ["window", "browser", "server"])
def test_every_mode_serves_this_computer_only_and_no_remote_images(
    launch: Launch, mode: str
) -> None:
    launch.start("--mode", mode)

    assert set(launch.middleware) == {ContentSecurityPolicy, TrustedHostMiddleware}


def test_the_local_clock_carries_its_utc_offset() -> None:
    assert local_now().utcoffset() is not None


def test_window_mode_opens_a_native_window_with_native_dialogs(launch: Launch) -> None:
    options = launch.start()

    assert options["native"] is True
    assert options["show"] is True
    assert options["window_size"] == (1360, 900)
    assert options["host"] == "127.0.0.1"
    assert options["port"] is None
    _controller, dialogs, clipboard = launch.pages[-1]
    assert isinstance(dialogs, NativeDialogs)
    assert isinstance(clipboard, BrowserClipboard)
    assert launch.rendered == 1


@pytest.mark.parametrize("mode", ["window", "browser", "server"])
def test_every_mode_shows_pyscribes_icon(launch: Launch, mode: str) -> None:
    options = launch.start("--mode", mode)

    assert options["favicon"] == str(ICON)
    assert ICON.read_bytes() == (ROOT / icon.ICO).read_bytes()


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_window_elsewhere_than_on_windows_gets_the_icon_from_pywebview(
    launch: Launch, platform: str
) -> None:
    launch.platform = platform

    launch.start()

    assert launch.window_icons == [str(WINDOW_ICON)]
    assert WINDOW_ICON.read_bytes() == (ROOT / icon.PNG).read_bytes()


def test_a_window_on_windows_gets_its_icon_from_nicegui(launch: Launch) -> None:
    """NiceGUI sets the title bar's and the taskbar's icon from a favicon file on Windows."""
    launch.platform = "win32"

    launch.start()

    assert launch.window_icons == []


def test_a_browser_tab_needs_no_window_icon(launch: Launch) -> None:
    launch.platform = "linux"

    launch.start("--mode", "browser")

    assert launch.window_icons == []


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


@pytest.mark.parametrize("port", ["0", "70000", "-5", "http", "8080.5", "\u00b2"])
def test_a_port_out_of_range_is_an_argument_error(
    launch: Launch, capsys: pytest.CaptureFixture[str], port: str
) -> None:
    with pytest.raises(SystemExit) as exited:
        launch.main("--mode", "server", "--port", port)

    assert exited.value.code == 2
    assert "must be a number from 1 to 65535" in capsys.readouterr().err
    assert launch.runs == []


def test_the_port_is_refused_in_window_mode_where_it_would_be_ignored(
    launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        launch.main("--port", "8123")

    assert exited.value.code == 2
    assert "--port only applies with --mode browser or --mode server" in capsys.readouterr().err
    assert launch.runs == []


def test_a_busy_port_is_named_before_anything_starts(
    launch: Launch, capsys: pytest.CaptureFixture[str]
) -> None:
    launch.busy_ports.add(8123)

    with pytest.raises(SystemExit) as exited:
        launch.main("--mode", "server", "--port", "8123")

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
        launch.main("--mode", "browser")

    assert "Port 8080 is already in use. Choose another one with --port" in capsys.readouterr().err


def test_a_port_is_free_unless_something_listens_on_it() -> None:
    any_free_port = 0
    with socket.create_server(("127.0.0.1", 0)) as listening:
        taken = int(listening.getsockname()[1])

        assert not app_module.port_is_free(taken)
        assert app_module.port_is_free(any_free_port)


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


@pytest.fixture(autouse=True)
def _log_into_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with log_into(tmp_path, monkeypatch):
        yield


def test_settings_whose_lock_cannot_be_taken_exit_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = tmp_path / "settings.json"
    settings.with_suffix(".lock").mkdir()

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(settings)])

    assert exited.value.code == 1
    assert "settings.lock" in capsys.readouterr().err


def test_the_window_icon_goes_to_pywebview_through_nicegui(monkeypatch: pytest.MonkeyPatch) -> None:
    start_args: dict[str, object] = {}
    monkeypatch.setattr(app.native, "start_args", start_args)

    Outside().window_icon(str(WINDOW_ICON))

    assert start_args == {"icon": str(WINDOW_ICON)}


def test_jobs_left_on_the_worker_are_followed_again_when_the_app_starts(tmp_path: Path) -> None:
    reference = "http://worker.example/v1/jobs/run-7"
    said = Transcript(utterances=(), model="german-turbo", language="de")
    runner = ResumingRunner(ScriptedJob([Done(said)], reference=reference))
    asked: list[TranscriptionSettings] = []

    def worker(settings: TranscriptionSettings) -> ResumingRunner:
        asked.append(settings)
        return runner

    with launched(tmp_path) as started:
        store, run_id = stored_run(tmp_path / "runs", NOW)
        store.save_status(
            run_id, JobStatus(state=JobState.RUNNING, started_at=NOW, remote_job=reference)
        )
        started.worker_runner = worker
        started.start()
        statuses = started.controller.runs.statuses
        wait_until(
            lambda: (s := statuses().get(run_id)) is not None and s.state is JobState.DONE,
            what="the job to be done",
        )

    stored = store.load_status(run_id)  # after the app: a second store skips its lock
    assert stored is not None
    assert stored.state is JobState.DONE
    assert runner.resumed == [reference]
    assert asked == [TranscriptionSettings()]


def test_old_audio_is_looked_at_only_once_the_job_states_are_read(tmp_path: Path) -> None:
    started_early: list[set[str]] = []
    before = set(threading.enumerate())

    def worker(settings: TranscriptionSettings) -> Resuming | None:
        started_early.append({thread.name for thread in set(threading.enumerate()) - before})
        return worker_runner(settings)

    with launched(tmp_path) as started:
        started.worker_runner = worker
        started.start()

    [threads] = started_early
    assert "automation" in threads
    assert "audio-cleanup" not in threads


def test_the_app_prepares_the_wave_of_a_file_it_was_given(tmp_path: Path) -> None:
    source = tmp_path / "talk.flac"
    sf.write(source, np.full(16_000, 0.5, dtype=np.float32), 16_000)
    with launched(tmp_path) as started:
        started.start()
        controller = started.controller
        controller.transcription.set_auto_transcribe(enabled=False)
        run_id = controller.actions.import_file(source).info.id
        wave = controller.runs.run_dir(run_id) / "waveform.json"
        wait_until(wave.exists, what="the wave to be prepared")
