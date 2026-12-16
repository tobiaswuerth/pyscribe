import logging
import threading
from collections.abc import Callable
from functools import partial

logger = logging.getLogger(__name__)


class Worker:
    def __init__(self, name: str, *, every_s: float) -> None:
        self._name = name
        self._every_s = every_s
        self._wake = threading.Condition()
        self._woken = False
        self._stopping = False
        self._thread: threading.Thread | None = None

    @property
    def stopping(self) -> bool:
        with self._wake:
            return self._stopping

    def start(self, turn: Callable[[], None]) -> None:
        self._thread = threading.Thread(
            target=partial(self._run, turn), name=self._name, daemon=True
        )
        self._thread.start()

    def wake(self) -> None:
        with self._wake:
            self._woken = True
            self._wake.notify_all()

    def stop(self, timeout: float = 10.0) -> None:
        with self._wake:
            self._stopping = True
            self._wake.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self, turn: Callable[[], None]) -> None:
        while True:
            try:
                turn()
            except Exception:
                # Its next turn may well work: one failure must not end what the app does unasked.
                logger.exception("The %s thread failed; it carries on", self._name)
            with self._wake:
                self._wake.wait_for(lambda: self._woken or self._stopping, self._every_s)
                if self._stopping:
                    return
                self._woken = False
