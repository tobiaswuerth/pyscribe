from collections.abc import Callable
from pathlib import Path

import pytest
from hang_guards import WAIT_S
from nicegui import Client, ui
from ui_harness import echo_play, page_env, shows


async def test_the_tests_page_may_take_as_long_to_build_as_any_wait_of_theirs(
    tmp_path: Path,
) -> None:
    """NiceGUI gives a page 3 s by default, on the real clock: a busy machine took longer."""
    async for _env in page_env(tmp_path, echo_play):
        [page] = [p for p in Client.page_routes.pages.values() if p.path == "/"]

        assert page.response_timeout == WAIT_S


@pytest.mark.parametrize("say", [ui.label, ui.notify], ids=["label", "message"])
@pytest.mark.parametrize(
    ("text", "wanted", "shown"),
    [
        ("Zebras", "Zebra", False),
        ("Unzebra", "zebra", False),
        ("Zebra", "Zebra", True),
        ("Zebra: two stripes.", "two stripes.", True),
        ("Zebra (striped)", "(striped)", True),
        ("The `zebra` herd", "`", True),
        ("Zebra:striped", "Zebra:", True),
        ("Zebra:striped", ":striped", True),
        ("Zebra:striped", ":stripe", False),
    ],
)
async def test_a_text_is_seen_only_in_whole_words(
    tmp_path: Path, say: Callable[[str], object], text: str, wanted: str, *, shown: bool
) -> None:
    async for env in page_env(tmp_path, echo_play):
        assert env.user.client
        with env.user.client:
            _ = say(text)

        assert shows(env.user, wanted) is shown
