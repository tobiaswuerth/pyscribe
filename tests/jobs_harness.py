import threading
import time

from pyscribe.domain.jobs import JobState
from pyscribe.jobs.manager import JobManager

LOCKED = "The process cannot access the file because it is being used by another process"


def state_of(manager: JobManager, run_id: str) -> JobState:
    status = manager.watch.status(run_id)
    assert status is not None
    return status.state


def wait_idle(manager: JobManager, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while manager.watch.busy:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        threading.Event().wait(min(0.01, remaining))
    return True
