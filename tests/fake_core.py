import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import override

from fakes import FakeBackend, FakeClock, FakeStream
from hang_guards import wait_released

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
    reference: str | None = None

    def acknowledge(self) -> None:
        return None


class PlainRunner:
    def release(self, reference: str) -> bool:
        del reference
        return False


Script = Sequence[EngineEvent | threading.Event]
"""Events to report in turn; at an Event, the job waits until a test sets it."""


class ScriptedJob(PlainJob):
    def __init__(
        self,
        events: Script = (),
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
        if not self._events:
            self.release.wait(timeout)
            return None
        event = self._events[0]
        if isinstance(event, threading.Event):
            if event.wait(timeout):
                self._events.pop(0)
            return None
        self._events.pop(0)
        return event

    @override
    def acknowledge(self) -> None:
        self.acknowledged = True

    def cancel(self) -> None:
        if self._hold_cancel is not None:
            wait_released(self._hold_cancel, "the test never released the cancel")
        self.finished = True
        self.release.set()


class ScriptedRunner(PlainRunner):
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


class ResumingRunner(ScriptedRunner):
    """Follows again the jobs of one worker, as the remote runner does after a restart."""

    def __init__(self, job: RunningJob, worker: str = "http://worker.example") -> None:
        super().__init__(job)
        self._worker = worker
        self.resumed: list[str] = []

    def owns(self, reference: str) -> bool:
        return reference.startswith(f"{self._worker}/")

    def resume(self, reference: str, cancel: CancelSignal) -> RunningJob:
        del cancel
        self.resumed.append(reference)
        return self.job


class PlayingRunner(PlainRunner):
    def __init__(self, play: Callable[[EngineRequest], Script]) -> None:
        self._play = play

    @property
    def name(self) -> str:
        return "local"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del cancel
        tracks = tuple(str(run_dir / track.file) for track in info.tracks)
        request = EngineRequest(tracks=tracks, options=options, cuts=info.cuts)
        return ScriptedJob(self._play(request))


TRACK = TrackInfo(
    file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
)


def one_track_info(run_id: str, created: datetime) -> RunInfo:
    return RunInfo(
        id=run_id, created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=(TRACK,)
    )


def stored_run(root: Path, created: datetime) -> tuple[RunStore, str]:
    store = RunStore(root)
    run_id, path = store.folders.create(created)
    (path / TRACK.file).write_bytes(b"")
    store.save_info(one_track_info(run_id, created))
    return store, run_id


def started_manager(store: RunStore, now: datetime) -> JobManager:
    manager = JobManager(store, now=lambda: now, clock=FakeClock().now)
    manager.start()
    return manager
