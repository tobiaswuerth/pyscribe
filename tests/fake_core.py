"""Test doubles for the recording core, jobs and worker tests."""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from fakes import FakeBackend, FakeStream

from pyscribe.audio.backend import BlockCallback
from pyscribe.domain.devices import AudioDevice
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineEvent
from pyscribe.jobs.runners import RunningJob


@dataclass
class CrashingBackend(FakeBackend):
    """Opens devices fine until armed; then opening one runs `before_crash` and raises."""

    armed: bool = False
    before_crash: Callable[[], None] = lambda: None

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        if self.armed:
            self.before_crash()
            msg = "audio driver crashed"
            raise RuntimeError(msg)
        return super().open_stream(device, on_block)


class ScriptedJob:
    """Plays `events` one per poll, then idles until released."""

    def __init__(
        self, events: Sequence[EngineEvent] = (), hold_cancel: threading.Event | None = None
    ) -> None:
        self._events = list(events)
        self._hold_cancel = hold_cancel
        self.release = threading.Event()
        self.finished = False

    def poll(self, timeout: float) -> EngineEvent | None:
        if self._events:
            return self._events.pop(0)
        self.release.wait(timeout)
        return None

    def cancel(self) -> None:
        """Stop the job, but only once `hold_cancel` (when given) is set: a job slow to stop."""
        if self._hold_cancel is not None:
            self._hold_cancel.wait(30)
        self.finished = True
        self.release.set()


class ScriptedRunner:
    """Starts the given job for every run."""

    def __init__(self, job: RunningJob) -> None:
        self.job = job

    @property
    def name(self) -> str:
        return "scripted"

    def start(self, run_dir: Path, info: RunInfo, options: TranscriptionOptions) -> RunningJob:
        del run_dir, info, options
        return self.job
