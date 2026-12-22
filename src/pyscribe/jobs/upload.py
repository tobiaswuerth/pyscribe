import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx2

from pyscribe.domain.runs import RunInfo
from pyscribe.jobs.protocol import Created, Manifest
from pyscribe.jobs.runners import CancelSignal

UPLOAD_ATTEMPTS = 3
DONE_WAKE_S = 5.0
NOT_PROCESSED = (
    httpx2.ConnectError,
    httpx2.ConnectTimeout,
    httpx2.WriteError,
    httpx2.WriteTimeout,
)
"""Network errors before the worker can have received the whole upload. After any other (no answer
for 600 s, a reset while waiting) the worker may already run the job, and a second upload would
run it twice."""
logger = logging.getLogger(__name__)


@dataclass
class Transfer:
    client: httpx2.Client
    run_dir: Path
    info: RunInfo
    manifest: Manifest
    cancel: CancelSignal
    hint: str = ""
    """Which side to update, once the worker has answered the question before the upload."""


class Upload:
    """The upload on a thread of its own, so that Abort need not wait for the network."""

    def __init__(
        self,
        send: Callable[[], Created],
        abandon: Callable[[Created | Exception], None],
        wake_s: float = DONE_WAKE_S,
        done: threading.Event | None = None,
    ) -> None:
        self._send = send
        self._abandon = abandon
        self._wake_s = wake_s
        self._lock = threading.Lock()
        self._outcome: Created | Exception | None = None
        self._abandoned = False
        self.done = done or threading.Event()
        """Set when the upload ended, and by Abort."""
        threading.Thread(target=self._run, name="remote-upload", daemon=True).start()

    def created(self) -> Created | None:
        """None if Abort came first: the upload cleans up on its own.

        No deadline: the upload ends by the network timeouts of each of its steps, or by Abort.
        """
        while not self.done.wait(self._wake_s):
            continue
        with self._lock:
            outcome = self._outcome
            if outcome is None:
                self._abandoned = True
                return None
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def _run(self) -> None:
        outcome: Created | Exception
        try:
            outcome = self._send()
        except Exception as error:
            logger.debug("The upload ended with an error", exc_info=True)
            outcome = error
        with self._lock:
            self._outcome = outcome
            abandoned = self._abandoned
        self.done.set()
        if abandoned:
            self._abandon(outcome)
