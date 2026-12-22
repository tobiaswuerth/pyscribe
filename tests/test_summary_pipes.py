import ctypes
import os
import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from typing import Protocol, override

import pytest
from fake_audio_libs import library
from hang_guards import WAIT_S

from pyscribe.summary.pipes import (
    CancellingStopper,
    InputWriter,
    OutputReader,
    PollingStopper,
    Stopper,
    readable,
    windows_handle,
    writable,
)


class _Call(Protocol):
    def __call__(self, *args: object) -> object: ...


class _Kernel32(ctypes.CDLL):
    def __init__(self, thread: int | None = 77) -> None:  # the system's library is not loaded
        self.calls: list[tuple[object, ...]] = []

        def answer(name: str, result: object) -> _Call:
            def call(*args: object) -> object:
                self.calls.append((name, *args))
                return result

            return call

        self.GetCurrentThreadId = lambda: 4242
        self.OpenThread = answer("OpenThread", thread)
        self.CancelSynchronousIo = answer("CancelSynchronousIo", 1)
        self.CloseHandle = answer("CloseHandle", 1)


def test_the_readiness_check_says_whether_something_waits_to_be_read() -> None:
    sending, receiving = socket.socketpair()
    with sending, receiving:
        before = readable(receiving.fileno(), 0.0)
        sending.sendall(b"x")

        assert (before, readable(receiving.fileno(), WAIT_S)) == (False, True)


def test_the_readiness_check_says_whether_a_write_would_be_taken_at_once() -> None:
    sending, receiving = socket.socketpair()
    with sending, receiving:
        before = writable(sending.fileno(), WAIT_S)
        sending.settimeout(0)
        with suppress(BlockingIOError):
            while True:
                sending.send(b"x" * 65_536)

        assert (before, writable(sending.fileno(), 0.0)) == (True, False)


if sys.platform == "win32":

    @contextmanager
    def _numbered_past_select_s_limit(descriptor: int) -> Iterator[int]:
        yield descriptor  # Windows' select takes any socket, whatever its number

else:
    import fcntl
    import resource

    @contextmanager
    def _numbered_past_select_s_limit(descriptor: int) -> Iterator[int]:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 2048), hard))
        try:
            high = fcntl.fcntl(descriptor, fcntl.F_DUPFD, 1024)
            try:
                yield high
            finally:
                os.close(high)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


def test_the_readiness_check_takes_a_descriptor_numbered_past_select_s_limit() -> None:
    sending, receiving = socket.socketpair()
    with sending, receiving, _numbered_past_select_s_limit(receiving.fileno()) as high:
        sending.sendall(b"x")

        assert readable(high, WAIT_S)


def test_a_polling_read_yields_the_output_until_the_pipe_ends() -> None:
    reading, writing = os.pipe()
    os.write(writing, b"Plan")
    os.close(writing)

    with os.fdopen(reading, "rb") as output:
        assert list(PollingStopper(lambda _fd, _wait_s: True).chunks(output)) == [b"Plan"]


def test_a_stopped_polling_read_ends_while_nothing_comes() -> None:
    waits: list[float] = []

    def nothing_yet(_fd: int, wait_s: float) -> bool:
        waits.append(wait_s)
        if len(waits) == 2:
            stopper.interrupt()
        return False

    stopper = PollingStopper(nothing_yet)
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as output, os.fdopen(writing, "wb"):
        assert list(stopper.chunks(output)) == []

    assert [wait_s > 0 for wait_s in waits] == [True, True, False]


def test_a_stopped_polling_read_yields_what_is_still_in_the_pipe_first() -> None:
    waits: list[float] = []

    def once(_fd: int, wait_s: float) -> bool:
        waits.append(wait_s)
        return len(waits) == 1

    stopper = PollingStopper(once)
    stopper.interrupt()
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as output, os.fdopen(writing, "wb", 0) as held_open:
        held_open.write(b"Plan")

        assert list(stopper.chunks(output)) == [b"Plan"]

    assert waits == [0.0, 0.0]


def test_a_reader_with_a_polling_stopper_reads_a_pipe_to_its_end() -> None:
    reading, writing = os.pipe()
    os.write(writing, b"Plan")
    os.close(writing)

    output = os.fdopen(reading, "rb")
    reader = OutputReader(output, 1 << 20, lambda: None, PollingStopper(lambda _fd, _wait_s: True))

    assert reader.ended_within(WAIT_S)
    assert bytes(reader.data) == b"Plan"


def test_a_polling_write_waits_for_the_pipe_before_each_part_it_is_sure_to_take() -> None:
    waits: list[float] = []

    def every_other_time(_fd: int, wait_s: float) -> bool:
        waits.append(wait_s)
        return len(waits) % 2 == 0

    data = bytes(range(256)) * 5
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as taken:
        with os.fdopen(writing, "wb") as pipe:
            PollingStopper(can_write=every_other_time).feed(pipe, data)
        assert taken.read() == data

    assert len(waits) == 2 * 3  # 1280 bytes, 512 at a time
    assert min(waits) > 0


def test_a_stopped_polling_write_ends_while_the_pipe_takes_nothing() -> None:
    asked: list[int] = []

    def never(fd: int, _wait_s: float) -> bool:
        asked.append(fd)
        if len(asked) == 2:
            stopper.interrupt()
        return False

    stopper = PollingStopper(can_write=never)
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as taken, os.fdopen(writing, "wb") as pipe:
        stopper.feed(pipe, b"Plan")
        pipe.close()
        assert (len(asked), taken.read()) == (2, b"")


@pytest.mark.parametrize(("stopped", "taken"), [(False, b"Plan"), (True, b"")])
def test_a_cancelling_write_writes_all_until_it_is_stopped(taken: bytes, *, stopped: bool) -> None:
    stopper = CancellingStopper(_Kernel32())
    if stopped:
        stopper.interrupt()
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as output:
        with os.fdopen(writing, "wb") as pipe:
            stopper.feed(pipe, b"Plan")

        assert output.read() == taken


@pytest.mark.parametrize(
    "stopper",
    [PollingStopper(can_write=lambda _fd, _wait_s: True), CancellingStopper(_Kernel32())],
    ids=["polling", "cancelling"],
)
def test_a_program_that_reads_no_more_ends_the_write_and_closes_its_pipe(stopper: Stopper) -> None:
    reading, writing = os.pipe()
    os.close(reading)
    pipe = os.fdopen(writing, "wb")

    writer = InputWriter(pipe, b"Plan", stopper)

    assert writer.ended_within(WAIT_S)
    assert pipe.closed


class _Stubborn(PollingStopper):
    def __init__(self, stops_at: int) -> None:
        super().__init__(lambda _fd, _wait_s: False)
        self._stops_at = stops_at
        self.interrupts = 0

    @property
    def gave_in(self) -> bool:
        return self.interrupts >= self._stops_at

    @override
    def interrupt(self) -> None:
        self.interrupts += 1
        if self.interrupts == self._stops_at:
            super().interrupt()


class _ReaderOfAStubborn(OutputReader):
    """Its thread gets the time it needs to end, so that a busy machine costs no further try."""

    def __init__(self, reading: int, stopper: _Stubborn) -> None:
        self._stubborn = stopper
        super().__init__(os.fdopen(reading, "rb"), 1 << 20, lambda: None, stopper)

    @override
    def ended_within(self, wait_s: float) -> bool:
        return super().ended_within(WAIT_S if self._stubborn.gave_in else 0.0)


@pytest.mark.parametrize(
    ("stops_at", "wait_s", "tried", "ended"),
    [(2, 0.15, 2, True), (5, 0.1, 2, False), (5, 0.0, 1, False)],
)
def test_a_stop_tries_again_until_the_reader_ends_or_its_wait_runs_out(
    stops_at: int, wait_s: float, tried: int, *, ended: bool
) -> None:
    reading, writing = os.pipe()
    stopper = _Stubborn(stops_at)
    reader = _ReaderOfAStubborn(reading, stopper)

    try:
        assert reader.stop(wait_s) is ended
        assert stopper.interrupts == tried
    finally:
        os.close(writing)
        while not stopper.gave_in:
            stopper.interrupt()
        assert reader.ended_within(WAIT_S)


def test_a_cancelling_stop_reaches_only_the_thread_that_opened_itself_until_it_ends() -> None:
    kernel32 = _Kernel32()
    stopper = CancellingStopper(kernel32)

    stopper.interrupt()
    stopper.own()
    stopper.interrupt()
    stopper.release()
    stopper.release()
    stopper.interrupt()

    assert kernel32.calls == [
        ("OpenThread", 0x0001, 0, 4242),
        ("CancelSynchronousIo", 77),
        ("CloseHandle", 77),
    ]


def test_a_thread_that_could_not_open_itself_is_neither_cancelled_nor_closed() -> None:
    kernel32 = _Kernel32(thread=None)
    stopper = CancellingStopper(kernel32)

    stopper.own()
    stopper.interrupt()
    stopper.release()

    assert [call[0] for call in kernel32.calls] == ["OpenThread"]


class _Pipe(_Kernel32):
    """Windows' look into a pipe, answering what the test says is waiting there.

    None is a pipe that has ended: Windows refuses to look, and promises nothing of the count.
    """

    def __init__(self, *waiting: int | None) -> None:
        super().__init__()
        self._waiting = list(waiting)
        self.PeekNamedPipe = self._peek

    def _peek(self, handle: int, *arguments: object) -> int:
        self.calls.append(("PeekNamedPipe", handle))
        waiting = self._waiting.pop(0)
        count = arguments[3]
        assert isinstance(count, ctypes._Pointer)
        count.contents.value = 9 if waiting is None else waiting
        return 0 if waiting is None else 1


def _as_handle(fd: int) -> int:
    return -fd


def _stopped(kernel32: _Pipe) -> CancellingStopper:
    stopper = CancellingStopper(kernel32, _as_handle)
    stopper.interrupt()
    return stopper


def test_a_cancelling_read_yields_the_output_until_the_pipe_ends() -> None:
    reading, writing = os.pipe()
    os.write(writing, b"Plan")
    os.close(writing)

    with os.fdopen(reading, "rb") as output:
        assert list(CancellingStopper(_Pipe(), _as_handle).chunks(output)) == [b"Plan"]


@pytest.mark.parametrize("then", [0, None], ids=["held open", "ended"])
def test_a_stopped_cancelling_read_yields_what_is_still_in_the_pipe_first(then: int | None) -> None:
    kernel32 = _Pipe(4, then)
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb") as output, os.fdopen(writing, "wb", 0) as held_open:
        held_open.write(b"Plan")

        assert list(_stopped(kernel32).chunks(output)) == [b"Plan"]
        assert kernel32.calls == [("PeekNamedPipe", -output.fileno())] * 2


def test_a_read_that_fails_once_stopped_looks_again_and_otherwise_is_raised() -> None:
    kernel32 = _Pipe(4, 0)
    reading, writing = os.pipe()
    with os.fdopen(reading, "rb"), os.fdopen(writing, "wb") as unreadable:
        cancelled = list(_stopped(kernel32).chunks(unreadable))
        with pytest.raises(OSError, match="Bad file descriptor"):
            list(CancellingStopper(_Pipe(), _as_handle).chunks(unreadable))

    assert cancelled == []
    assert [call[0] for call in kernel32.calls] == ["PeekNamedPipe", "PeekNamedPipe"]


def test_windows_knows_a_pipe_by_the_handle_of_its_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "msvcrt", library("msvcrt", get_osfhandle=_as_handle))

    assert windows_handle(7) == -7
