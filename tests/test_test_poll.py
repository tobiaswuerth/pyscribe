import threading

import pytest
from fakes import WAIT_S
from ui_harness import poll


async def test_a_wait_that_gives_up_shows_what_every_thread_was_doing() -> None:
    release = threading.Event()

    def stuck_in_the_background() -> None:
        release.wait(WAIT_S)

    thread = threading.Thread(target=stuck_in_the_background, daemon=True)
    thread.start()

    with pytest.raises(AssertionError, match="in stuck_in_the_background"):
        await poll(lambda: False, deadline_s=0.1)

    release.set()
    thread.join(WAIT_S)
    assert not thread.is_alive()
