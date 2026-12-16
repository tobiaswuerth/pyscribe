import logging
import sys
import threading

import pytest
from hang_guards import WAIT_S, threads_end

from pyscribe.ui.control.worker import Worker


def test_a_worker_left_running_does_not_keep_python_from_exiting(
    pytester: pytest.Pytester,
) -> None:
    script = pytester.makepyfile(
        left_running="""
        from pyscribe.ui.control.worker import Worker

        worker = Worker("left-running", every_s=3600)
        worker.start(lambda: None)
        print("left a worker running")
        """
    )

    result = pytester.run(sys.executable, script, timeout=WAIT_S)

    assert result.ret == 0
    result.stdout.fnmatch_lines(["left a worker running"])


def test_a_turn_that_fails_is_logged_and_the_worker_takes_its_next_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    turns: list[int] = []
    second = threading.Event()

    def turn() -> None:
        turns.append(len(turns))
        if len(turns) == 1:
            msg = "the summary tool printed nothing"
            raise RuntimeError(msg)
        second.set()

    worker = Worker("failing-once", every_s=3600)
    with caplog.at_level(logging.ERROR), threads_end():
        worker.start(turn)
        worker.wake()
        assert second.wait(WAIT_S)
        worker.stop()

    assert "the summary tool printed nothing" in caplog.text


@pytest.mark.parametrize(("every_s", "woken"), [(3600.0, True), (0.01, False)])
def test_a_worker_takes_a_turn_at_once_then_when_woken_or_its_time_has_come(
    *, every_s: float, woken: bool
) -> None:
    turns = threading.Semaphore(0)
    worker = Worker("turns", every_s=every_s)
    with threads_end():
        worker.start(turns.release)
        assert turns.acquire(timeout=WAIT_S)
        if woken:
            worker.wake()
        assert turns.acquire(timeout=WAIT_S)
        worker.stop()

    assert worker.stopping


def test_a_wake_brings_one_more_turn_not_a_stream_of_them() -> None:
    turns = threading.Semaphore(0)
    taken: list[int] = []

    def turn() -> None:
        taken.append(len(taken))
        turns.release()

    worker = Worker("once-per-wake", every_s=3600)
    with threads_end():
        worker.start(turn)
        assert turns.acquire(timeout=WAIT_S)
        worker.wake()
        assert turns.acquire(timeout=WAIT_S)
        worker.stop()

    assert taken == [0, 1]
