import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import count

import pytest
from hang_guards import (
    WAIT_S,
    Clock,
    joined,
    poll,
    started_pid,
    take_overdue,
    threads_end,
    wait_released,
    wait_until,
)


def _past_every_deadline() -> Clock:
    return partial(next, count(0.0, WAIT_S))


@contextmanager
def _stuck_in_the_background() -> Iterator[None]:
    started, release = threading.Event(), threading.Event()

    def stuck_in_the_background() -> None:
        started.set()
        wait_released(release, "the test never let the thread go")

    with threads_end():
        threading.Thread(target=stuck_in_the_background, name="stuck", daemon=True).start()
        assert started.wait(WAIT_S)
        try:
            yield
        finally:
            release.set()


async def test_a_wait_that_gives_up_shows_what_every_thread_was_doing() -> None:
    with (
        _stuck_in_the_background(),
        pytest.raises(AssertionError, match="in stuck_in_the_background"),
    ):
        await poll(lambda: False, clock=_past_every_deadline())


def test_a_wait_until_that_gives_up_shows_what_every_thread_was_doing() -> None:
    with (
        _stuck_in_the_background(),
        pytest.raises(AssertionError, match="in stuck_in_the_background"),
    ):
        wait_until(lambda: False, clock=_past_every_deadline(), what="the test")


def test_a_wait_until_names_what_it_waited_for() -> None:
    with pytest.raises(AssertionError, match="the queue to drain"):
        wait_until(lambda: False, clock=_past_every_deadline(), what="the queue to drain")


def test_a_join_that_runs_out_names_the_thread_and_shows_what_every_thread_was_doing() -> None:
    with _stuck_in_the_background():
        stuck = next(t for t in threading.enumerate() if t.name == "stuck")
        with pytest.raises(
            AssertionError,
            match=r"(?s)the saver still runs; every thread then:.*in stuck_in_the_background",
        ):
            joined(stuck, within=0.0, what="the saver")


def test_a_join_of_a_thread_that_ended_passes() -> None:
    thread = threading.Thread(target=lambda: None)
    thread.start()

    joined(thread)


def test_a_fake_that_waited_in_vain_fails_the_test_that_ends() -> None:
    wait_released(threading.Event(), "the test never let the fake go", within=0.0)

    [overdue] = take_overdue()

    assert overdue.startswith("the test never let the fake go; every thread then:")


def test_a_fake_that_was_released_leaves_nothing_overdue() -> None:
    released = threading.Event()
    released.set()

    wait_released(released, "the test never let the fake go")

    assert take_overdue() == []


@dataclass
class _Process:
    pid: int | None


def test_a_process_without_a_pid_fails_the_test_instead_of_probing_pid_zero() -> None:
    with pytest.raises(AssertionError, match="never started"):
        started_pid(_Process(None))


def test_a_started_process_gives_its_pid() -> None:
    assert started_pid(_Process(4242)) == 4242
