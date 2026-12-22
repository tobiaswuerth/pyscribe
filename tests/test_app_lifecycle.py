import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from app_harness import Launch, launched, log_into
from samples import MIC

from pyscribe import app as app_module
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.storage.instance import AlreadyRunningError, hold_folder_lock
from pyscribe.storage.runs import RunStore
from pyscribe.summary.prompt import SummaryError


@pytest.fixture
def launch(tmp_path: Path) -> Iterator[Launch]:
    with launched(tmp_path) as started:
        yield started


def test_the_app_starts_and_shows_the_problem_when_the_sound_server_is_down(
    launch: Launch,
) -> None:
    launch.backend.list_error = OSError("sound server is down")

    launch.start()

    assert launch.rendered == 1
    assert launch.controller.devices.error == "sound server is down"
    assert launch.controller.devices.listed == []


def test_the_page_gets_the_controller_of_the_saved_settings(launch: Launch, tmp_path: Path) -> None:
    launch.start()

    assert launch.controller.folder.path == tmp_path / "runs"
    assert [d.id for d in launch.controller.devices.listed] == [MIC.id]


def test_the_first_start_chooses_the_device_this_computer_can_use(
    launch: Launch,
) -> None:
    launch.settings.write_text(json.dumps({"save_dir": str(launch.settings.parent / "runs")}))
    launch.device = ComputeDevice.CPU

    launch.start()

    assert launch.controller.settings.transcription.options.device is ComputeDevice.CPU


def test_a_stored_device_is_kept(launch: Launch) -> None:
    launch.device = ComputeDevice.CPU

    launch.start()

    assert launch.controller.settings.transcription.options.device is ComputeDevice.CUDA


def test_closing_the_app_frees_the_save_folder(launch: Launch) -> None:
    launch.start()
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock(launch.controller.folder.path)

    for handler in launch.shutdown_handlers:
        handler()

    hold_folder_lock(launch.controller.folder.path).close()


def test_no_summary_is_started_once_the_app_is_closing(launch: Launch) -> None:
    launch.start()
    [shutdown] = launch.shutdown_handlers

    shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        launch.controller._s.summarizer.summarize(
            "[00:00:01] Speaker 1: Hallo", SummaryChoice(), language="German", context=""
        )
    launch.shutdown_handlers.clear()


def test_closing_the_app_saves_the_recording(launch: Launch) -> None:
    launch.start()
    launch.controller.devices.toggle(MIC.id)
    run_id = launch.controller.recording.start()
    [shutdown] = launch.shutdown_handlers

    shutdown()

    [saved] = launch.controller.runs.views()
    assert launch.controller.recording.status().run_id is None
    assert saved.id == run_id
    assert saved.info is not None
    assert saved.info.state is RecordingState.COMPLETE
    launch.shutdown_handlers.clear()


def _cut_off_by_a_crash(store: RunStore) -> str:
    run_id, _ = store.folders.create(datetime(2026, 11, 26, 9, 30, tzinfo=UTC))
    store.save_info(
        RunInfo(
            id=run_id,
            created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
            duration_s=0,
            state=RecordingState.RECORDING,
            tracks=(),
        )
    )
    return run_id


def test_a_recording_a_crash_cut_off_is_recovered_on_start(
    launch: Launch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path / "runs")
    run_id = _cut_off_by_a_crash(store)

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


def test_the_app_logs_into_the_log_folder_of_the_user(launch: Launch, tmp_path: Path) -> None:
    run_id = _cut_off_by_a_crash(RunStore(tmp_path / "runs"))

    launch.start()

    logged = (tmp_path / app_module.LOG_FILE).read_text(encoding="utf-8")
    assert f"Recording {run_id} was interrupted" in logged


def test_window_mode_names_no_address(launch: Launch, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=app_module.__name__):
        launch.start()

    assert "serves" not in caplog.text


@pytest.fixture(autouse=True)
def _log_into_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with log_into(tmp_path, monkeypatch):
        yield
