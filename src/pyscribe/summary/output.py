"""A program's output, read on a thread of its own until the pipe ends or no one waits for it.

A process outside the program's job or group may hold the pipe open long after the program
ended. The reader then stops once it is no longer awaited, rather than block until that process
lets go.
"""

import ctypes
import os
import selectors
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import IO, Protocol

_CHUNK = 1 << 16
_STOP_TRIES = 100
_STOP_WAIT_S = 0.05
"""Between tries to stop a read: a try may come just before the reader starts its next read."""
_WAKE_S = 0.1
"""How long a POSIX read waits for output before it looks whether it was stopped."""
_THREAD_TERMINATE = 0x0001
"""The right CancelSynchronousIo needs."""


class Stopper(Protocol):
    def own(self) -> None:
        """Prepare, on the reader's thread, before it reads."""
        ...

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]: ...

    def interrupt(self) -> None: ...

    def release(self) -> None:
        """Let go, on the reader's thread, of what `own` took."""
        ...


def readable(fd: int, wait_s: float) -> bool:
    # Not select.select, which refuses descriptors from 1024 on.
    with selectors.DefaultSelector() as selector:
        selector.register(fd, selectors.EVENT_READ)
        return bool(selector.select(wait_s))


class PollingStopper:
    """POSIX: a read waits a moment at a time for output, and looks for a stop in between."""

    def __init__(self, ready: Callable[[int, float], bool] = readable) -> None:
        self._readable = ready
        self._stopping = threading.Event()

    def own(self) -> None:
        return

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        output = stream.fileno()
        while not self._stopping.is_set():
            if self._readable(output, _WAKE_S):
                chunk = os.read(output, _CHUNK)
                if not chunk:
                    return
                yield chunk

    def interrupt(self) -> None:
        self._stopping.set()

    def release(self) -> None:
        return


class CancellingStopper:
    """Windows reads a pipe only blocking: a stop cancels the read under way on its thread."""

    def __init__(self, kernel32: ctypes.CDLL) -> None:
        self._kernel32 = kernel32
        self._lock = threading.Lock()
        self._thread: int | None = None
        """Opened by the reader itself, closed as it ends: its id may be another's by then."""
        self._interrupted = False

    def own(self) -> None:
        with self._lock:
            current = self._kernel32.GetCurrentThreadId()
            self._thread = self._kernel32.OpenThread(_THREAD_TERMINATE, 0, current) or None

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        while True:
            try:
                chunk = stream.read(_CHUNK)
            except OSError:
                # A cancelled read fails as an invalid argument, the C library's word for it.
                with self._lock:
                    if self._interrupted:
                        return
                raise
            if not chunk:
                return
            yield chunk

    def interrupt(self) -> None:
        with self._lock:
            self._interrupted = True
            if self._thread is not None:
                self._kernel32.CancelSynchronousIo(self._thread)

    def release(self) -> None:
        with self._lock:
            if self._thread is not None:
                self._kernel32.CloseHandle(self._thread)
                self._thread = None


class OutputReader:
    def __init__(
        self, stream: IO[bytes], limit: int, over: Callable[[], None], stopper: Stopper
    ) -> None:
        self._stream = stream
        self._limit = limit
        self._over = over
        self._stopper = stopper
        self.data = bytearray()
        self.too_long = False
        self._thread = threading.Thread(target=self._read, name="summary-output", daemon=True)
        self._thread.start()

    def _read(self) -> None:
        try:
            self._stopper.own()
            with self._stream:
                for chunk in self._stopper.chunks(self._stream):
                    if len(self.data) + len(chunk) > self._limit:
                        self.too_long = True
                        self._over()
                        return
                    self.data += chunk
        finally:
            self._stopper.release()

    def ended_within(self, wait_s: float) -> bool:
        self._thread.join(timeout=wait_s)
        return not self._thread.is_alive()

    def stop(self, *, tries: int = _STOP_TRIES) -> bool:
        for _ in range(tries):
            self._stopper.interrupt()
            if self.ended_within(_STOP_WAIT_S):
                return True
        return False


class Awaited(Protocol):
    def ended_within(self, wait_s: float) -> bool: ...

    def stop(self) -> bool: ...


def drained(
    readers: Sequence[Awaited], wait_s: float, clock: Callable[[], float] = time.monotonic
) -> bool:
    """Wait at most `wait_s` in all for the readers to end; stop those that have not by then."""
    deadline = clock() + wait_s
    ended = True
    for reader in readers:
        ended = ended and reader.ended_within(deadline - clock())
        if not ended:
            reader.stop()
    return ended
