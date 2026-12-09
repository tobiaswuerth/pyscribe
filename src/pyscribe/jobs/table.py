"""What the job queue knows at this moment, shared by its callers and its thread."""

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.runners import CancelSignal, Runner


@dataclass(eq=False)
class JobTable:
    """The statuses, the queue and the running job, guarded by `lock`.

    The callers of the job manager queue and abort jobs while its thread runs them: one condition
    keeps both views consistent and wakes whoever waits for a change.
    """

    lock: threading.Condition = field(default_factory=threading.Condition)
    statuses: dict[str, JobStatus] = field(default_factory=dict)
    pending: dict[str, tuple[TranscriptionOptions, Runner]] = field(default_factory=dict)
    queue: deque[str] = field(default_factory=deque)
    cancels: dict[str, CancelSignal] = field(default_factory=dict)
    """The abort signal of the running job."""
    orphans: dict[str, str] = field(default_factory=dict)
    """Jobs left on a worker (by a crash or an outage): address -> run id."""
    queueing: set[str] = field(default_factory=set)
    """Runs whose first status is being written by `enqueue`."""
    running: str | None = None
    stopping: bool = False

    def wait_while(self, waiting: Callable[[], bool], timeout: float) -> bool:
        """Wait up to `timeout` seconds for `waiting` (read under the lock) to turn False."""
        end = monotonic() + timeout
        with self.lock:
            while waiting():
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self.lock.wait(remaining)
        return True
