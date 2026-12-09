import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import RUNTIME_TARGET, EngineEvent, EngineRequest
from pyscribe.engine.process import EngineJob


class CancelSignal:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._interrupts: list[Callable[[], None]] = []

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> bool:
        return self._event.wait(timeout)

    def set(self) -> None:
        with self._lock:
            self._event.set()
            interrupts = list(self._interrupts)
        for interrupt in interrupts:
            interrupt()

    @contextmanager
    def on_set(self, interrupt: Callable[[], None]) -> Iterator[None]:
        """`interrupt` runs on the aborting thread."""
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._interrupts.append(interrupt)
        if already:
            interrupt()
        try:
            yield
        finally:
            with self._lock:
                if interrupt in self._interrupts:
                    self._interrupts.remove(interrupt)


class RunningJob(Protocol):
    @property
    def finished(self) -> bool: ...

    @property
    def reference(self) -> str | None:
        """What a later PyScribe needs to delete this job from its backend, if it left one."""
        ...

    def poll(self, timeout: float) -> EngineEvent | None: ...

    def acknowledge(self) -> None:
        """Tell the backend the transcript was saved, so it may delete what it kept for it."""
        ...

    def cancel(self) -> None: ...


class Runner(Protocol):
    @property
    def name(self) -> str: ...

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob: ...

    def release(self, reference: str) -> bool:
        """Return False if this runner does not own the job."""
        ...


class LocalRunner:
    def __init__(self, target: str = RUNTIME_TARGET) -> None:
        self._target = target

    @property
    def name(self) -> str:
        return "local"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> EngineJob:
        del cancel  # starting a local engine takes a moment, not a network
        tracks = tuple(str(run_dir / t.file) for t in info.tracks)
        return EngineJob(EngineRequest(tracks=tracks, options=options), self._target)

    def release(self, reference: str) -> bool:
        del reference  # an engine process leaves nothing behind
        return False
