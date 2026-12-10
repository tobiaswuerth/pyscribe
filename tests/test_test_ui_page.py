from pathlib import Path

from hang_guards import WAIT_S
from nicegui import Client
from ui_harness import echo_play, page_env


async def test_the_tests_page_may_take_as_long_to_build_as_any_wait_of_theirs(
    tmp_path: Path,
) -> None:
    """NiceGUI gives a page 3 s by default, on the real clock: a busy machine took longer."""
    async for _env in page_env(tmp_path, echo_play):
        [page] = [p for p in Client.page_routes.pages.values() if p.path == "/"]

        assert page.response_timeout == WAIT_S
