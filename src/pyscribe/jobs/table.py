import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.runners import CancelSignal, Resuming, Runner


@dataclass(frozen=True, slots=True)
class Fresh:
    options: TranscriptionOptions
    runner: Runner


@dataclass(frozen=True, slots=True)
class Resumed:
    """A job a crash or an outage left on a worker, followed again."""

    reference: str
    runner: Resuming


type Task = Fresh | Resumed


@dataclass(eq=False)
class JobTable:
    # The callers of the job manager queue and abort jobs while its thread runs them: one
    # condition keeps both views consistent and wakes whoever waits for a change.

    lock: threading.Condition = field(default_factory=threading.Condition)
    statuses: dict[str, JobStatus] = field(default_factory=dict)
    pending: dict[str, Task] = field(default_factory=dict)
    queue: deque[str] = field(default_factory=deque)
    cancels: dict[str, CancelSignal] = field(default_factory=dict)
    """The abort signal of the running job."""
    orphans: dict[str, str] = field(default_factory=dict)
    """Jobs left on a worker (by a crash or an outage): address -> run id."""
    queueing: set[str] = field(default_factory=set)
    """Runs whose first status is being written by `enqueue`."""
    running: str | None = None
    stopping: bool = False
    transcribed: list[Callable[[str], None]] = field(default_factory=list[Callable[[str], None]])
    """Told the run id of each job that ends well, under the lock: whoever sees the job done also
    sees them told. They must only take note, without waiting."""

    def wait_while(self, waiting: Callable[[], bool], timeout: float) -> bool:
        end = monotonic() + timeout
        with self.lock:
            while waiting():
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self.lock.wait(remaining)
        return True
