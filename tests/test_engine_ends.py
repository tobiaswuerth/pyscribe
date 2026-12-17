import threading
from typing import Never, override

import pytest
from engine_fakes import EndingProcess, Ends, StubbornProcess, TimedPipe
from fakes import at_line
from hang_guards import (
    WAIT_S,
    guarded,
    joined,
    threads_end,
    wait_released,
    wait_until,
)

from pyscribe.engine import process
from pyscribe.engine.api import EngineEvent, Progress
from pyscribe.engine.process import KILL_TIMEOUT_S


def _stubborn_engine() -> tuple[process._Engine, StubbornProcess]:
    stubborn = StubbornProcess()
    return process._Engine(stubborn, Ends(), Ends()), stubborn


def test_an_engine_that_survives_terminate_is_killed() -> None:
    engine, stubborn = _stubborn_engine()

    engine.stop(KILL_TIMEOUT_S)

    assert stubborn.calls == [
        ("terminate", None),
        ("join", KILL_TIMEOUT_S),
        ("kill", None),
        ("join", KILL_TIMEOUT_S),
    ]


def test_an_engine_is_waited_for_as_long_as_it_was_told() -> None:
    engine, stubborn = _stubborn_engine()

    engine.stop(3 * WAIT_S)

    assert {timeout for name, timeout in stubborn.calls if name == "join"} == {3 * WAIT_S}


def test_ending_an_engine_that_does_not_end_on_its_own_kills_it() -> None:
    stubborn, pipe = StubbornProcess(), TimedPipe()

    process._Engine(stubborn, Ends(), pipe, clock=pipe.clock).end(KILL_TIMEOUT_S)

    assert pipe.now == KILL_TIMEOUT_S
    assert stubborn.calls == [
        ("terminate", None),
        ("join", KILL_TIMEOUT_S),
        ("kill", None),
        ("join", KILL_TIMEOUT_S),
    ]


def test_an_engine_that_ends_when_told_is_waited_for_no_longer() -> None:
    ending, pipe = EndingProcess(), TimedPipe(ends_at=1.0)

    guarded(lambda: process._Engine(ending, Ends(), pipe, clock=pipe.clock).end(KILL_TIMEOUT_S))

    assert pipe.now == 1.0
    assert ending.calls == [("join", KILL_TIMEOUT_S)]


class _SlowMessage:
    """One long message: reading it lasts until the test lets it end."""

    def __init__(self) -> None:
        self.reading = threading.Event()
        self.release = threading.Event()

    def poll(self, timeout: float, /) -> bool:
        del timeout
        return not self.release.is_set()

    def recv(self) -> EngineEvent:
        self.reading.set()
        wait_released(self.release, "the test never let the message end")
        return Progress("Working", 0.5)

    def close(self) -> None:
        return None


def test_an_engine_is_not_ended_while_a_message_from_it_is_half_read() -> None:
    stubborn, pipe = StubbornProcess(), _SlowMessage()
    engine = process._Engine(stubborn, Ends(), pipe)
    got: list[EngineEvent | None] = []

    with threads_end():
        reader = threading.Thread(target=lambda: got.append(engine.next_event(WAIT_S)))
        reader.start()
        assert pipe.reading.wait(WAIT_S)
        stopper = threading.Thread(target=engine.stop, args=(KILL_TIMEOUT_S,))
        stopper.start()
        wait_until(
            lambda: at_line(stopper, "_Engine.stop", "self._reading.acquire"),
            what="the end of the engine to wait for the message",
        )
        assert stubborn.calls == []
        pipe.release.set()
        joined(reader)
        joined(stopper)

    assert got == [Progress("Working", 0.5)]
    assert stubborn.calls[0] == ("terminate", None)


def test_an_engine_whose_message_never_ends_is_ended_once_its_wait_is_over() -> None:
    stubborn, pipe = StubbornProcess(), _SlowMessage()
    engine = process._Engine(stubborn, Ends(), pipe)

    with threads_end():
        reader = threading.Thread(target=engine.next_event, args=(WAIT_S,))
        reader.start()
        assert pipe.reading.wait(WAIT_S)
        engine.stop(0.0)
        pipe.release.set()
        joined(reader)

    assert stubborn.calls[0] == ("terminate", None)


class _CutShort:
    def poll(self, timeout: float, /) -> bool:
        del timeout
        return True

    def recv(self) -> Never:
        raise AssertionError  # as multiprocessing does on Windows for a message cut short

    def close(self) -> None:
        return None


def test_a_message_cut_short_by_the_end_of_the_engine_ends_the_wait() -> None:
    ending = EndingProcess()

    assert process._Engine(ending, Ends(), _CutShort()).next_event(WAIT_S) is None
    assert ending.calls == [("join", WAIT_S)]


class _TakenByAnother:
    """A message is there at 1 s, but another thread reads it first; the next comes at `next_s`."""

    def __init__(self, next_s: float) -> None:
        self.now = 0.0
        self._due = [1.0, next_s]
        self._taken = False

    def clock(self) -> float:
        return self.now

    def poll(self, timeout: float, /) -> bool:
        if timeout == 0.0 and not self._taken:
            self._taken = True
            self._due.pop(0)
            return False
        if self._due and self._due[0] <= self.now + timeout:
            self.now = max(self.now, self._due[0])
            return True
        self.now += timeout
        return False

    def recv(self) -> EngineEvent:
        self._due.pop(0)
        return Progress("Working", 0.5)

    def close(self) -> None:
        return None


@pytest.mark.parametrize(
    ("next_s", "got", "waited"), [(3.0, Progress("Working", 0.5), 3.0), (7.0, None, 5.0)]
)
def test_a_message_another_thread_reads_first_leaves_the_rest_of_the_wait(
    next_s: float, got: EngineEvent | None, waited: float
) -> None:
    pipe = _TakenByAnother(next_s)
    engine = process._Engine(StubbornProcess(), Ends(), pipe, clock=pipe.clock)

    assert engine.next_event(5.0) == got
    assert pipe.now == waited


class _OneCloseAtATime(Ends):
    """A second close of the handle while the first one runs fails, as Windows does."""

    def __init__(self) -> None:
        self.closing = threading.Event()
        self.release = threading.Event()

    @override
    def close(self) -> None:
        if self.closing.is_set():
            msg = "[WinError 6] The handle is invalid"
            raise OSError(msg)
        self.closing.set()
        wait_released(self.release, "the test never let the close finish")
        self.closing.clear()


def test_an_engine_ended_by_two_threads_at_once_is_ended_once() -> None:
    events = _OneCloseAtATime()
    engine = process._Engine(StubbornProcess(), Ends(), events)
    errors: list[OSError] = []

    def stop() -> None:
        try:
            engine.stop(KILL_TIMEOUT_S)
        except OSError as error:
            errors.append(error)

    with threads_end():
        first, second = (threading.Thread(target=stop) for _ in range(2))
        first.start()
        assert events.closing.wait(WAIT_S)
        second.start()
        wait_until(
            lambda: bool(errors) or at_line(second, "_Engine.stop", "with self._lock"),
            what="a failure or the engine to wait for its lock",
        )
        events.release.set()
        for stopper in (first, second):
            joined(stopper)

    assert errors == []
