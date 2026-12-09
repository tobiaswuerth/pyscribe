import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from itertools import count

import pytest
from hang_guards import WAIT_S, Clock, poll, threads_end, wait_until


def _past_every_deadline() -> Clock:
    return partial(next, count(0.0, WAIT_S))


@contextmanager
def _stuck_in_the_background() -> Iterator[None]:
    started, release = threading.Event(), threading.Event()

    def stuck_in_the_background() -> None:
        started.set()
        release.wait(WAIT_S)

    with threads_end():
        threading.Thread(target=stuck_in_the_background, daemon=True).start()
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
        wait_until(lambda: False, clock=_past_every_deadline())
