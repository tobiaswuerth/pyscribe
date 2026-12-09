"""Helpers the controller tests share."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from fakes import (
    FakeBackend,
    FakeClock,
    FakeHub,
    FakeSummarizer,
    make_device,
)

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.devices import DeviceKind
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.services import Services

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)


MIC = make_device("Mic A", DeviceKind.INPUT, 1000)


SPEAKERS = make_device("Speakers B", DeviceKind.OUTPUT, 1000)


WORKER = "http://gpu-box:41738"


@contextmanager
def running_controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    settings_store = SettingsStore(tmp_path / "settings.json")
    settings_store.save(Settings(save_dir=tmp_path / "runs", selected_devices=(MIC.id, "gone")))
    store = RunStore(tmp_path / "runs")
    backend = FakeBackend(devices=[MIC])
    jobs = JobManager(store, now=lambda: NOW)
    folder_lock = FolderLock(tmp_path / "runs")
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=Recorder(backend, store, clock=FakeClock(), wall_clock=lambda: NOW, pump=None),
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        summarizer=FakeSummarizer(),
        stop_summaries=lambda: None,
        hub=FakeHub().hub(tmp_path / "models"),
        folder_lock=folder_lock,
        clock=clock.now,
    )
    controller = AppController(services, settings_store.load())
    controller.devices.refresh()
    yield controller
    jobs.shutdown()
    folder_lock.close()


def backend_of(controller: AppController) -> FakeBackend:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    return backend


def transcribed_run(controller: AppController) -> str:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()
    utterances = (
        Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo zusammen"),
        Utterance(start=2, end=3, speaker="Speaker 2", text="Grüezi"),
    )
    transcript = Transcript(utterances=utterances, model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)
    return run_id


def summarizer(controller: AppController) -> FakeSummarizer:
    summarizer = controller._s.summarizer
    assert isinstance(summarizer, FakeSummarizer)
    return summarizer


def rebuilt(services: Services) -> AppController:
    """Build a controller on these services and their saved settings, as the app does."""
    built = AppController(services, services.settings_store.load())
    built.devices.refresh()
    return built


def with_hub(controller: AppController, fake: FakeHub, tmp_path: Path) -> AppController:
    return rebuilt(replace(controller._s, hub=fake.hub(tmp_path / "models")))


def corrupt(controller: AppController, run_id: str, name: str) -> None:
    (controller.runs.run_dir(run_id) / name).write_text("{broken", encoding="utf-8")


def recorded_run(controller: AppController) -> str:
    """Record a run that is not transcribed."""
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()
    return run_id


def notes_folder(tmp_path: Path, name: str) -> Path:
    """Make a folder to save notes in, as a vault of the user's would be."""
    folder = tmp_path / "vaults" / name
    folder.mkdir(parents=True)
    return folder.resolve()
