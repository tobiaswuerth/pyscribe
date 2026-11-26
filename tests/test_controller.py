from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock, make_device

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.controller import AppController, Services

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
MIC = make_device("Mic A", DeviceKind.INPUT, 1000)


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs", selected_devices=(MIC.id, "gone")))
    store = RunStore(tmp_path / "elsewhere")
    backend = FakeBackend(devices=[MIC])
    jobs = JobManager(store, now=lambda: NOW)
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=FakeClock()),
        recorder=Recorder(
            backend, store, clock=FakeClock(), wall_clock=lambda: NOW, run_loop=False
        ),
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
    )
    controller = AppController(services)
    controller.refresh_devices()
    yield controller
    jobs.shutdown()


def test_store_follows_the_saved_folder(controller: AppController, tmp_path: Path) -> None:
    assert controller.save_dir == tmp_path / "runs"
    assert controller.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_unplugged_selected_device_is_skipped_when_recording(controller: AppController) -> None:
    run_id = controller.start_recording()

    assert controller.recorder_status().devices == {MIC.id}
    assert run_id
    controller.stop_recording()


def test_unknown_device_is_explained(controller: AppController) -> None:
    with pytest.raises(ValueError, match="no longer available"):
        controller.toggle_device("input:Unplugged")


def test_folder_cannot_change_while_recording(controller: AppController, tmp_path: Path) -> None:
    controller.start_recording()

    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.set_save_dir(tmp_path / "new")
    controller.stop_recording()


def test_run_on_and_model_settings_are_saved(controller: AppController, tmp_path: Path) -> None:
    controller.set_run_on("cpu")
    controller.set_model("parakeet-cpu")
    controller.set_max_speakers(3)
    controller.set_diarize(enabled=False)

    saved = SettingsStore(tmp_path / "settings.json").load().transcription
    assert saved.backend == "local"
    assert saved.options.device is ComputeDevice.CPU
    assert (saved.options.model, saved.options.max_speakers, saved.options.diarize) == (
        "parakeet-cpu",
        3,
        False,
    )
    assert controller.run_on == "cpu"
    assert isinstance(controller.runner(), LocalRunner)


def test_remote_runner_uses_saved_url(controller: AppController) -> None:
    controller.set_run_on("remote")
    controller.set_remote(" http://gpu-box:8765 ", " key ")

    assert controller.run_on == "remote"
    assert controller.transcription.remote_url == "http://gpu-box:8765"
    assert isinstance(controller.runner(), RemoteRunner)


def test_invalid_remote_url_is_rejected_when_used(controller: AppController) -> None:
    controller.set_run_on("remote")
    controller.set_remote("gpu-box", "key")

    with pytest.raises(ValueError, match="http"):
        controller.runner()
