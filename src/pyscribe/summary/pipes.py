# A program's output and input, each on a thread of its own until the pipe ends or the thread is
# stopped. All a program wrote is in the pipe once the program has ended, but the pipe may not end
# then: a process outside the program's job or group can hold it open much longer. So the threads
# are stopped once the program has ended: a reader reads what the pipe still holds, and none waits
# for more.

import ctypes
import os
import selectors
import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from functools import partial
from importlib import import_module
from typing import IO, Protocol

_CHUNK = 1 << 16
_STOP_WAIT_S = 0.05
"""Between tries to stop a read: a try may come just before the reader starts its next read."""
_WAKE_S = 0.1
"""How long a POSIX read or write waits for the pipe before it looks whether it was stopped."""
_SAFE_WRITE = 512
"""What POSIX lets a program write to a pipe that is ready for it without blocking."""
_THREAD_TERMINATE = 0x0001
"""The right CancelSynchronousIo needs."""


class Stopper(Protocol):
    def own(self) -> None:
        """Prepare, on the pipe's thread, before it reads or writes."""
        ...

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        """All of the stream or, once interrupted, what waits in it to be read."""
        ...

    def feed(self, stream: IO[bytes], data: bytes) -> None:
        """Write all of the data or, once interrupted, no more of it."""
        ...

    def interrupt(self) -> None: ...

    def release(self) -> None:
        """Let go, on the pipe's thread, of what `own` took."""
        ...


def _ready(event: int, fd: int, wait_s: float) -> bool:
    # Not select.select, which refuses descriptors from 1024 on.
    with selectors.DefaultSelector() as selector:
        selector.register(fd, event)
        return bool(selector.select(wait_s))


readable = partial(_ready, selectors.EVENT_READ)
writable = partial(_ready, selectors.EVENT_WRITE)


class PollingStopper:
    """POSIX: waits a moment at a time for the pipe, and looks for a stop in between."""

    def __init__(
        self,
        can_read: Callable[[int, float], bool] = readable,
        can_write: Callable[[int, float], bool] = writable,
    ) -> None:
        self._readable = can_read
        self._writable = can_write
        self._stopping = threading.Event()

    def own(self) -> None:
        return

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        output = stream.fileno()
        while True:
            stopping = self._stopping.is_set()
            if self._readable(output, 0.0 if stopping else _WAKE_S):
                chunk = os.read(output, _CHUNK)
                if not chunk:
                    return
                yield chunk
            elif stopping:
                return

    def feed(self, stream: IO[bytes], data: bytes) -> None:
        pipe, left = stream.fileno(), memoryview(data)
        while left and not self._stopping.is_set():
            if self._writable(pipe, _WAKE_S):
                left = left[os.write(pipe, left[:_SAFE_WRITE]) :]

    def interrupt(self) -> None:
        self._stopping.set()

    def release(self) -> None:
        return


class _Msvcrt(Protocol):
    def get_osfhandle(self, fd: int, /) -> int: ...


def windows_handle(fd: int) -> int:
    msvcrt: _Msvcrt = import_module("msvcrt")
    return msvcrt.get_osfhandle(fd)


class CancellingStopper:
    """Windows uses a pipe only blocking: a stop cancels the read or write under way."""

    def __init__(
        self, kernel32: ctypes.CDLL, handle_of: Callable[[int], int] = windows_handle
    ) -> None:
        self._kernel32 = kernel32
        self._handle_of = handle_of
        self._lock = threading.Lock()
        self._thread: int | None = None
        """Opened by the thread itself, closed as it ends: its id may be another's by then."""
        self._interrupted = False

    def own(self) -> None:
        with self._lock:
            current = self._kernel32.GetCurrentThreadId()
            self._thread = self._kernel32.OpenThread(_THREAD_TERMINATE, 0, current) or None

    def chunks(self, stream: IO[bytes]) -> Iterator[bytes]:
        output = stream.fileno()
        while not self._stopping() or self._holds_more(output):
            try:
                chunk = os.read(output, _CHUNK)
            except OSError:
                # A cancelled read fails as an invalid argument, the C library's word for it.
                if self._stopping():
                    continue
                raise
            if not chunk:
                return
            yield chunk

    def feed(self, stream: IO[bytes], data: bytes) -> None:
        left = memoryview(data)
        while left and not self._stopping():
            left = left[os.write(stream.fileno(), left) :]

    def _stopping(self) -> bool:
        with self._lock:
            return self._interrupted

    def _holds_more(self, output: int) -> bool:
        waiting = ctypes.c_uint32()
        looked = self._kernel32.PeekNamedPipe(  # refused once the pipe has ended
            self._handle_of(output), None, 0, None, ctypes.pointer(waiting), None
        )
        return bool(looked and waiting.value)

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


class PipeThread:
    def __init__(self, name: str, stopper: Stopper, work: Callable[[], None]) -> None:
        self._stopper = stopper
        self._work = work
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._stopper.own()
            self._work()
        finally:
            self._stopper.release()

    def ended_within(self, wait_s: float) -> bool:
        self._thread.join(timeout=wait_s)
        return not self._thread.is_alive()

    def stop(self, wait_s: float) -> bool:
        """Say whether the thread ended within the wait."""
        for _ in range(max(1, round(wait_s / _STOP_WAIT_S))):
            self._stopper.interrupt()
            if self.ended_within(_STOP_WAIT_S):
                return True
        return False


class OutputReader(PipeThread):
    def __init__(
        self, stream: IO[bytes], limit: int, over: Callable[[], None], stopper: Stopper
    ) -> None:
        self._stream = stream
        self._limit = limit
        self._over = over
        self.data = bytearray()
        self.too_long = False
        self.whole = False
        super().__init__("summary-output", stopper, partial(self._read, stopper))

    def _read(self, stopper: Stopper) -> None:
        with self._stream:
            for chunk in stopper.chunks(self._stream):
                if len(self.data) + len(chunk) > self._limit:
                    self.too_long = True
                    self._over()
                    return
                self.data += chunk
        self.whole = True


class InputWriter(PipeThread):
    def __init__(self, stream: IO[bytes], data: bytes, stopper: Stopper) -> None:
        super().__init__("summary-input", stopper, partial(_feed, stream, data, stopper))


def _feed(stream: IO[bytes], data: bytes, stopper: Stopper) -> None:
    # A program that ends without reading all its input just gets less.
    with suppress(OSError), stream:
        stopper.feed(stream, data)
