import ctypes
import io
import os
import socket
import sys
from collections.abc import Buffer, Iterator
from contextlib import contextmanager
from typing import Protocol, override

import pytest
from fakes import FakeClock
from hang_guards import WAIT_S

from pyscribe.summary.output import (
    CancellingStopper,
    OutputReader,
    PollingStopper,
    drained,
    readable,
)


def test_the_readiness_check_says_whether_something_waits_to_be_read() -> None:
    sending, receiving = socket.socketpair()
    with sending, receiving:
        before = readable(receiving.fileno(), 0.0)
        sending.sendall(b"x")

        assert (before, readable(receiving.fileno(), WAIT_S)) == (False, True)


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

    assert len(waits) == 2


def test_a_reader_with_a_polling_stopper_reads_a_pipe_to_its_end() -> None:
    reading, writing = os.pipe()
    os.write(writing, b"Plan")
    os.close(writing)

    output = os.fdopen(reading, "rb")
    reader = OutputReader(output, 1 << 20, lambda: None, PollingStopper(lambda _fd, _wait_s: True))

    assert reader.ended_within(WAIT_S)
    assert bytes(reader.data) == b"Plan"


class _Stubborn(PollingStopper):
    def __init__(self, stops_at: int) -> None:
        super().__init__(lambda _fd, _wait_s: False)
        self._stops_at = stops_at
        self.interrupts = 0

    @override
    def interrupt(self) -> None:
        self.interrupts += 1
        if self.interrupts == self._stops_at:
            super().interrupt()


@pytest.mark.parametrize(("stops_at", "tries", "ended"), [(2, 3, True), (5, 2, False)])
def test_a_stop_tries_again_until_the_reader_ends_or_its_tries_run_out(
    stops_at: int, tries: int, *, ended: bool
) -> None:
    reading, writing = os.pipe()
    stopper = _Stubborn(stops_at)
    reader = OutputReader(os.fdopen(reading, "rb"), 1 << 20, lambda: None, stopper)

    try:
        assert reader.stop(tries=tries) is ended
        assert stopper.interrupts == min(stops_at, tries)
    finally:
        os.close(writing)
        stopper.interrupt()
        stopper.interrupt()
        stopper.interrupt()
        assert reader.ended_within(WAIT_S)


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


class _Reads(io.RawIOBase):
    def __init__(self, *answers: bytes | OSError) -> None:
        self._answers = list(answers)

    @override
    def readable(self) -> bool:
        return True

    @override
    def readinto(self, buffer: Buffer) -> int:
        if not self._answers:
            return 0
        answer = self._answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        with memoryview(buffer) as view:
            view[: len(answer)] = answer
        return len(answer)


def _stream(*answers: bytes | OSError) -> io.BufferedReader:
    return io.BufferedReader(_Reads(*answers))


def test_a_read_that_fails_once_stopped_ends_the_output_and_otherwise_is_raised() -> None:
    read = list(CancellingStopper(_Kernel32()).chunks(_stream(b"Plan")))
    stopped = CancellingStopper(_Kernel32())
    stopped.interrupt()
    cancelled = list(stopped.chunks(_stream(OSError(22, "Invalid argument"))))
    with pytest.raises(OSError, match="Invalid argument"):
        list(CancellingStopper(_Kernel32()).chunks(_stream(OSError(22, "Invalid argument"))))

    assert (read, cancelled) == ([b"Plan"], [])


class _Reader:
    def __init__(self, clock: FakeClock, takes_s: float) -> None:
        self._clock = clock
        self._takes_s = takes_s
        self.given: list[float] = []
        self.stopped = False

    def ended_within(self, wait_s: float) -> bool:
        self.given.append(wait_s)
        self._clock.advance(min(self._takes_s, wait_s))
        return self._takes_s <= wait_s

    def stop(self) -> bool:
        self.stopped = True
        return True


def test_the_readers_share_one_wait_and_those_left_after_it_are_stopped() -> None:
    clock = FakeClock()
    first, second = _Reader(clock, takes_s=0.25), _Reader(clock, takes_s=3.0)

    ended = drained([first, second], 0.75, clock.now)

    assert ended is False
    assert (first.given, second.given) == ([0.75], [0.5])
    assert (first.stopped, second.stopped) == (False, True)


def test_once_one_reader_ran_out_of_time_the_rest_are_stopped_without_a_wait() -> None:
    clock = FakeClock()
    first, second = _Reader(clock, takes_s=3.0), _Reader(clock, takes_s=0.0)

    ended = drained([first, second], 0.5, clock.now)

    assert ended is False
    assert (first.given, second.given) == ([0.5], [])
    assert (first.stopped, second.stopped) == (True, True)


def test_readers_that_end_in_time_are_drained_and_left_alone() -> None:
    clock = FakeClock()
    readers = [_Reader(clock, takes_s=0.1), _Reader(clock, takes_s=0.2)]

    assert drained(readers, 0.5, clock.now) is True
    assert [reader.stopped for reader in readers] == [False, False]
