import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.permission import MicrophonePermission
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.engine.hub import HuggingFace
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import GpuSwitch, LocalRunner, Runner
from pyscribe.jobs.workers import WorkerRunner, worker_runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import SettingsStore
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.search import RunSearch


class Summarizer(Protocol):
    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes: ...


class LocalRunners(Protocol):
    def __call__(self, engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner: ...


@dataclass(frozen=True, slots=True)
class Services:
    backend: AudioBackend
    monitor: LevelMonitor
    recorder: Recorder
    store: RunStore
    jobs: JobManager
    settings_store: SettingsStore
    now: Callable[[], datetime]
    summarizer: Summarizer
    stop_summaries: Callable[[], None]
    folder_lock: FolderLock
    local_runner: LocalRunners = LocalRunner
    engine: EngineHost = field(default_factory=EngineHost)
    worker_runner: WorkerRunner = worker_runner
    apple_silicon: bool = False
    """False unless the app finds a Mac whose GPU runs the models, so tests run alike anywhere."""
    hub: HuggingFace = field(default_factory=HuggingFace)
    clock: Callable[[], float] = time.monotonic
    search: Callable[[RunStore], RunSearch] = RunSearch
    microphones: MicrophonePermission | None = None
