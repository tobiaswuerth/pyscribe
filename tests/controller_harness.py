from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from fake_services import (
    SwitchFolderLock,
    SwitchJobs,
    SwitchRecorder,
    SwitchSettingsStore,
    SwitchStore,
)
from fakes import FakeBackend, FakeClock, FakeHub, FakeSummarizer, SwitchDisk
from samples import MIC, NOW

from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.permission import MicrophonePermission
from pyscribe.audio.run_files import RunFiles
from pyscribe.domain.devices import AudioDevice
from pyscribe.domain.notes import Summary
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.search import RunSearch
from pyscribe.ui.control.services import LocalRunners, Services

WORKER = "http://gpu-box:41738"


@dataclass(frozen=True)
class Wiring:
    devices: tuple[AudioDevice, ...] = (MIC,)
    selected_devices: tuple[str, ...] = (MIC.id, "gone")
    local_runner: LocalRunners = LocalRunner
    apple_silicon: bool = False
    microphones: MicrophonePermission | None = None
    hub: FakeHub = field(default_factory=FakeHub)
    search: Callable[[RunStore], RunSearch] = RunSearch
    newest_version: Callable[[], str | None] = lambda: None


@dataclass(frozen=True)
class WiredServices:
    services: Services
    settings_store: SwitchSettingsStore
    store: SwitchStore
    backend: FakeBackend
    recorder: SwitchRecorder
    jobs: SwitchJobs
    folder_lock: SwitchFolderLock
    summarizer: FakeSummarizer
    disk: SwitchDisk


@contextmanager
def wired_services(
    tmp_path: Path, clock: FakeClock, wiring: Wiring | None = None
) -> Iterator[WiredServices]:
    wiring = wiring or Wiring()
    settings_store = SwitchSettingsStore(tmp_path / "settings.json")
    settings_store.save(
        Settings(save_dir=tmp_path / "runs", selected_devices=wiring.selected_devices)
    )
    store = SwitchStore(tmp_path / "runs")
    backend = FakeBackend(devices=list(wiring.devices))
    disk = SwitchDisk()
    files = RunFiles(store, wall_clock=lambda: NOW, clock=clock, open_track=disk)
    recorder = SwitchRecorder(backend, files, pump=None)
    jobs = SwitchJobs(store, now=lambda: NOW, clock=clock.now)
    folder_lock = SwitchFolderLock(tmp_path / "runs")
    summarizer = FakeSummarizer()
    engine = EngineHost()
    services = Services(
        backend=backend,
        monitor=LevelMonitor(backend, clock=clock),
        recorder=recorder,
        store=store,
        jobs=jobs,
        settings_store=settings_store,
        now=lambda: NOW,
        summarizer=summarizer,
        stop_summaries=lambda: None,
        folder_lock=folder_lock,
        engine=engine,
        hub=wiring.hub.hub(tmp_path / "models"),
        local_runner=wiring.local_runner,
        apple_silicon=wiring.apple_silicon,
        microphones=wiring.microphones,
        clock=clock.now,
        search=wiring.search,
        newest_version=wiring.newest_version,
    )
    try:
        yield WiredServices(
            services,
            settings_store,
            store,
            backend,
            recorder,
            jobs,
            folder_lock,
            summarizer,
            disk,
        )
    finally:
        with ExitStack() as closing:  # as the app closes them, each even if one before fails
            closing.callback(folder_lock.close)
            closing.callback(engine.close)
            closing.callback(jobs.shutdown)


@contextmanager
def running_controller(
    tmp_path: Path, clock: FakeClock, wiring: Wiring | None = None
) -> Iterator[AppController]:
    with wired_services(tmp_path, clock, wiring) as wired:
        controller = AppController(wired.services, wired.settings_store.load())
        controller.devices.refresh()
        yield controller


def backend_of(controller: AppController) -> FakeBackend:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    return backend


@dataclass(frozen=True)
class ServiceFakes:
    recorder: SwitchRecorder
    store: SwitchStore
    jobs: SwitchJobs
    settings_store: SwitchSettingsStore
    folder_lock: SwitchFolderLock


def fakes_of(controller: AppController) -> ServiceFakes:
    services = controller._s
    assert isinstance(services.recorder, SwitchRecorder)
    assert isinstance(services.store, SwitchStore)
    assert isinstance(services.jobs, SwitchJobs)
    assert isinstance(services.settings_store, SwitchSettingsStore)
    assert isinstance(services.folder_lock, SwitchFolderLock)
    return ServiceFakes(
        services.recorder,
        services.store,
        services.jobs,
        services.settings_store,
        services.folder_lock,
    )


def transcribed_run(controller: AppController) -> str:
    run_id = recorded_run(controller)
    utterances = (
        Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo zusammen"),
        Utterance(start=2, end=3, speaker="Speaker 2", text="Grüezi"),
    )
    transcript = Transcript(utterances=utterances, model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)
    return run_id


def summarized_run(controller: AppController, decision: str = "moves to March") -> str:
    run_id = transcribed_run(controller)
    summary = Summary(
        markdown=f"## Decisions\n\n- **Calendar sync** {decision}.\n", model="haiku", created=NOW
    )
    controller._s.store.save_notes(
        run_id,
        controller.runs.notes(run_id).model_copy(update={"title": "Plan", "summary": summary}),
    )
    return run_id


def summarizer(controller: AppController) -> FakeSummarizer:
    summarizer = controller._s.summarizer
    assert isinstance(summarizer, FakeSummarizer)
    return summarizer


def rebuilt(services: Services) -> AppController:
    built = AppController(services, services.settings_store.load())
    built.devices.refresh()
    return built


def with_hub(controller: AppController, fake: FakeHub, tmp_path: Path) -> AppController:
    return rebuilt(replace(controller._s, hub=fake.hub(tmp_path / "models")))


def corrupt(controller: AppController, run_id: str, name: str) -> None:
    (controller.runs.run_dir(run_id) / name).write_text("{broken", encoding="utf-8")


def recorded_run(controller: AppController) -> str:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()
    return run_id


def notes_folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "vaults" / name
    folder.mkdir(parents=True)
    return folder.resolve()
