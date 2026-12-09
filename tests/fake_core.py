"""Test doubles for the recording core, jobs and worker tests."""

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import override

from fakes import WAIT_S, FakeBackend, FakeStream

from pyscribe.audio.backend import BlockCallback
from pyscribe.domain.devices import AudioDevice
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineEvent, EngineRequest
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.storage.runs import RunStore


@dataclass
class CrashingBackend(FakeBackend):
    """Opens devices fine until armed; then opening one runs `before_crash` and raises."""

    armed: bool = False
    before_crash: Callable[[], None] = lambda: None

    @override
    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> FakeStream:
        if self.armed:
            self.before_crash()
            msg = "audio driver crashed"
            raise RuntimeError(msg)
        return super().open_stream(device, on_block)


class PlainJob:
    """The parts of a job that a local one does not need: nothing to remember, nothing to delete."""

    reference: str | None = None

    def acknowledge(self) -> None:
        return None


class PlainRunner:
    """The part of a runner that a local one does not need: no jobs left behind on a backend."""

    def release(self, reference: str) -> bool:
        del reference
        return False


class ScriptedJob(PlainJob):
    """Plays `events` one per poll, then idles until released."""

    def __init__(
        self,
        events: Sequence[EngineEvent] = (),
        hold_cancel: threading.Event | None = None,
        reference: str | None = None,
    ) -> None:
        self._events = list(events)
        self._hold_cancel = hold_cancel
        self.reference = reference
        self.release = threading.Event()
        self.finished = False
        self.acknowledged = False

    def poll(self, timeout: float) -> EngineEvent | None:
        if self._events:
            return self._events.pop(0)
        self.release.wait(timeout)
        return None

    @override
    def acknowledge(self) -> None:
        self.acknowledged = True

    def cancel(self) -> None:
        """Stop the job, but only once `hold_cancel` (when given) is set: a job slow to stop."""
        if self._hold_cancel is not None:
            self._hold_cancel.wait(WAIT_S)
        self.finished = True
        self.release.set()


class ScriptedRunner(PlainRunner):
    """Starts the given job for every run."""

    def __init__(self, job: RunningJob) -> None:
        self.job = job

    @property
    def name(self) -> str:
        return "scripted"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del run_dir, info, options, cancel
        return self.job


class PlayingRunner(PlainRunner):
    """A local runner that starts no engine process.

    Each job plays the events `play` makes of its request, then idles until it is aborted.
    """

    def __init__(self, play: Callable[[EngineRequest], Sequence[EngineEvent]]) -> None:
        self._play = play

    @property
    def name(self) -> str:
        return "local"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del cancel
        tracks = tuple(str(run_dir / track.file) for track in info.tracks)
        return ScriptedJob(self._play(EngineRequest(tracks=tracks, options=options)))


def stored_run(root: Path, created: datetime) -> tuple[RunStore, str]:
    """Make a run folder with one (empty) track, ready to be transcribed."""
    store = RunStore(root)
    run_id, path = store.folders.create(created)
    (path / "01-mic.flac").write_bytes(b"")
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
    )
    info = RunInfo(
        id=run_id, created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=(track,)
    )
    store.save_info(info)
    return store, run_id


def started_manager(store: RunStore, now: datetime) -> JobManager:
    """Make a job manager whose clock stands still at `now` and start it."""
    manager = JobManager(store, now=lambda: now)
    manager.start()
    return manager
