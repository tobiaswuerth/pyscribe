"""What the controller drives: audio, recordings, jobs, settings, summaries and the clock."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from pyscribe.audio.backend import AudioBackend
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.audio.recorder import Recorder
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.engine.hub import HuggingFace
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner, Runner
from pyscribe.storage.instance import FolderLock
from pyscribe.storage.runs import RunStore
from pyscribe.storage.settings import SettingsStore
from pyscribe.summary.prompt import Notes


class Summarizer(Protocol):
    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes: ...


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
    """Ends the summaries that are running, so the app can close without waiting for them."""
    folder_lock: FolderLock
    """Holds the save folder, so that no other PyScribe records into it."""
    local_runner: Callable[[], Runner] = LocalRunner
    hub: HuggingFace = field(default_factory=HuggingFace)
    clock: Callable[[], float] = time.monotonic
    """Seconds for timing what the controller does on its own, such as looking for devices."""
