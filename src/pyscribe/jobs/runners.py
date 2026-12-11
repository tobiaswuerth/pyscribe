import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol

from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import RUNTIME_TARGET, Done, EngineEvent, EngineRequest, Failed, Progress
from pyscribe.engine.process import EngineJob
from pyscribe.storage.recognition import read_recognition

logger = logging.getLogger(__name__)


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


ON_THE_PROCESSOR = "The Apple GPU failed; transcribing on the processor"


class GpuSwitch(Protocol):
    def on(self) -> bool: ...

    def failed(self, reason: str) -> None:
        """Turn the GPU off, saying why; never raises."""
        ...


class EngineStart(Protocol):
    def __call__(self, *, apple_gpu: bool) -> RunningJob: ...


class GpuFirstJob:
    """Run a job on a Mac's GPU first, and again on its processor where the GPU fails.

    The models' Metal backends are new: one can fail, or end the engine process. Only if the
    processor then succeeds was the GPU the cause, and it is turned off.
    """

    def __init__(self, start: EngineStart, switch: GpuSwitch) -> None:
        self._start = start
        self._switch = switch
        self._job = start(apple_gpu=True)
        self._gpu_error: str | None = None

    @property
    def finished(self) -> bool:
        return self._job.finished

    @property
    def reference(self) -> str | None:
        return self._job.reference

    def poll(self, timeout: float) -> EngineEvent | None:
        event = self._job.poll(timeout)
        if isinstance(event, Failed) and self._gpu_error is None:
            self._gpu_error = event.error
            self._job = self._start(apple_gpu=False)
            return Progress(ON_THE_PROCESSOR, 0.0)
        if isinstance(event, Done) and self._gpu_error is not None:
            try:
                self._switch.failed(self._gpu_error)
            except Exception:
                # The transcript the processor made is what the user waits for, not the switch.
                logger.warning("Could not turn the Apple GPU off", exc_info=True)
        return event

    def acknowledge(self) -> None:
        self._job.acknowledge()

    def cancel(self) -> None:
        self._job.cancel()


def _kept_words(run_dir: Path, options: TranscriptionOptions) -> tuple[Word, ...] | None:
    kept = read_recognition(run_dir)
    if kept is None or (kept.model, kept.language) != (options.model, options.language):
        return None
    return kept.words


class LocalRunner:
    def __init__(self, target: str = RUNTIME_TARGET, *, gpu: GpuSwitch | None = None) -> None:
        self._target = target
        self._gpu = gpu

    @property
    def name(self) -> str:
        return "local"

    def start(
        self, run_dir: Path, info: RunInfo, options: TranscriptionOptions, cancel: CancelSignal
    ) -> RunningJob:
        del cancel  # starting a local engine takes a moment, not a network
        tracks = tuple(str(run_dir / t.file) for t in info.tracks)

        def engine(*, apple_gpu: bool) -> RunningJob:
            # Read at each start: a retry on the processor uses what the Apple GPU recognized.
            recognized = _kept_words(run_dir, options)
            request = EngineRequest(
                tracks=tracks, options=options, apple_gpu=apple_gpu, recognized=recognized
            )
            return EngineJob(request, self._target)

        if self._gpu is not None and self._gpu.on():
            return GpuFirstJob(engine, self._gpu)
        return engine(apple_gpu=False)

    def release(self, reference: str) -> bool:
        del reference  # an engine process leaves nothing behind
        return False
