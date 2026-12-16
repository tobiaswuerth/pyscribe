from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import Env, echo_play, element_of, page_env, settle

from pyscribe.storage.settings import PanelLayout
from pyscribe.ui.control.layout import RAIL_PX
from pyscribe.ui.view.page import RESIZE_EVENT


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _window(env: Env, width: int) -> None:
    env.user.find(marker="window").trigger(RESIZE_EVENT, width)
    await settle(env)


def _folded(env: Env) -> set[str]:
    return {
        panel
        for panel in ("recordings", "recorder")
        if element_of(env.user, f"splitter-{panel}", ui.splitter).value == RAIL_PX
    }


async def _press(env: Env, marker: str) -> None:
    env.user.find(marker=marker).click()
    await settle(env)


async def test_a_narrowing_window_folds_the_recordings_first_and_widening_opens_the_recorder_first(
    env: Env,
) -> None:
    await _window(env, 1100)
    assert _folded(env) == {"recordings"}
    await _window(env, 900)
    assert _folded(env) == {"recordings", "recorder"}

    await _window(env, 1100)
    assert _folded(env) == {"recordings"}
    await _window(env, 1400)
    assert _folded(env) == set()
    assert env.controller.layout.current == PanelLayout()


async def test_a_panel_folded_by_hand_stays_folded_when_there_is_room(env: Env) -> None:
    await _press(env, "collapse-recorder")

    await _window(env, 1400)

    assert _folded(env) == {"recorder"}


async def test_a_panel_opened_by_hand_in_a_narrow_window_stays_open_until_there_is_room(
    env: Env,
) -> None:
    await _window(env, 1100)
    await _press(env, "expand-recordings")
    assert _folded(env) == {"recorder"}

    await _window(env, 900)
    assert _folded(env) == {"recorder"}
    await _window(env, 1400)
    await _window(env, 1100)
    assert _folded(env) == {"recordings"}


async def test_a_panel_folded_for_space_folds_by_hand_too(env: Env) -> None:
    await _window(env, 1100)
    await _press(env, "expand-recordings")

    await _press(env, "collapse-recordings")
    await _window(env, 1400)

    assert _folded(env) == {"recordings"}
    assert not env.controller.layout.panel("recordings").open


async def test_a_panel_dragged_wider_folds_the_other_when_the_window_has_no_room_left(
    env: Env,
) -> None:
    await _window(env, 1300)

    env.user.find(marker="splitter-recorder").trigger("update:model-value", 440)
    await settle(env)

    assert _folded(env) == {"recordings"}
