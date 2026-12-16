import logging
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from ui_harness import Env, Machine, echo_play, page_env, settle

from pyscribe.ui.view.screen import SCREEN_EVENT


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _screen(env: Env, report: object) -> tuple[int, int, int, int] | None:
    env.user.find(marker="window").trigger(SCREEN_EVENT, report)
    await settle(env)
    assert env.placing is not None
    return env.placing.where


async def test_a_window_larger_than_the_screen_fills_its_free_area(env: Env) -> None:
    where = await _screen(env, {"x": 0, "y": 30, "width": 1280, "height": 690})

    assert where == (0, 30, 1280, 690)


async def test_a_window_too_wide_only_is_narrowed_and_stays_centred(env: Env) -> None:
    where = await _screen(env, {"x": -1280, "y": 0, "width": 1280, "height": 1000})

    assert where == (-1280, 50, 1280, 900)


async def test_a_window_too_high_only_is_lowered_and_stays_centred(env: Env) -> None:
    where = await _screen(env, {"x": 0, "y": 0, "width": 1600, "height": 700})

    assert where == (120, 0, 1360, 700)


async def test_a_screen_with_room_for_the_window_leaves_it_as_it_is(env: Env) -> None:
    where = await _screen(env, {"x": 0, "y": 0, "width": 1360, "height": 900})

    assert where is None


async def test_a_maximized_window_is_left_to_the_system(env: Env) -> None:
    env.controller.window.maximized()

    where = await _screen(env, {"x": 0, "y": 0, "width": 800, "height": 600})

    assert where is None


@pytest.mark.parametrize(
    "report",
    [None, "1280x690", {"x": 0, "y": 0, "width": "wide", "height": 690}, {"width": 800}],
)
async def test_a_screen_report_that_makes_no_sense_changes_nothing(
    env: Env, report: object
) -> None:
    where = await _screen(env, report)

    assert where is None


async def test_a_browser_tab_leaves_the_browser_window_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    small = {"x": 0, "y": 0, "width": 800, "height": 600}
    async for tab in page_env(tmp_path, echo_play, machine=Machine(native_window=False)):
        tab.user.find(marker="window").trigger(SCREEN_EVENT, small)
        await settle(tab)

        assert tab.page.w.placing is None
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
