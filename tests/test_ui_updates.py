from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import Env, Machine, echo_play, element_of, has_marker, page_env, settle

from pyscribe.ui.view.update_notice import HOW_TO_UPDATE, RELEASE_PAGE

NEWER = "999.0.0"


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, machine=Machine(newest_version=lambda: NEWER)):
        yield e


async def test_a_newer_release_is_shown_above_the_settings_with_how_to_update(env: Env) -> None:
    await settle(env)

    notice = element_of(env.user, "update-notice", ui.column)
    texts = [e.text for e in notice.descendants() if isinstance(e, ui.label)]
    assert texts == [f"PyScribe {NEWER} is available", HOW_TO_UPDATE]
    env.user.find(marker="update-notes").click()
    assert env.dialogs.opened == [RELEASE_PAGE.format(version=NEWER)]


async def test_a_release_hidden_is_not_shown_again(env: Env) -> None:
    await settle(env)

    env.user.find(marker="update-dismiss").click()
    await settle(env)

    assert not has_marker(env.user, "update-notice")
    assert env.controller.settings.skipped_version == NEWER


async def test_turning_the_check_off_hides_the_notice(env: Env) -> None:
    await settle(env)
    env.user.find(marker="settings").click()
    await settle(env)

    element_of(env.user, "check-updates", ui.switch).set_value(False)
    await settle(env)

    assert env.controller.settings.check_updates is False
    assert not has_marker(env.user, "update-notice")


async def test_this_release_shows_no_notice(tmp_path: Path) -> None:
    async for env in page_env(tmp_path, echo_play):
        await settle(env)

        assert not has_marker(env.user, "update-notice")
