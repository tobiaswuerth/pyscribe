import threading
from collections.abc import Callable


class Worker:
    def __init__(self, name: str) -> None:
        self.lock = threading.Condition()
        self.stopping = False
        self._name = name
        self._thread: threading.Thread | None = None

    def start(self, run: Callable[[], None]) -> None:
        self._thread = threading.Thread(target=run, name=self._name, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self.lock:
            self.stopping = True
            self.lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
