"""What the job queue tests share: a locked file's message, a run's state, waiting for idle."""

import threading
import time

from pyscribe.domain.jobs import JobState
from pyscribe.jobs.manager import JobManager

LOCKED = "The process cannot access the file because it is being used by another process"


def state_of(manager: JobManager, run_id: str) -> JobState:
    """Return the state of a run that the manager knows."""
    status = manager.watch.status(run_id)
    assert status is not None
    return status.state


def wait_idle(manager: JobManager, timeout: float) -> bool:
    """Wait until no job is queued or running; say whether that came within `timeout` s."""
    deadline = time.monotonic() + timeout
    while manager.watch.busy:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        threading.Event().wait(min(0.01, remaining))
    return True
