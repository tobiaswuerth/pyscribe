from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from samples import MIC
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    is_enabled,
    marked,
    page_env,
    sees,
    settle,
    until,
)

from pyscribe.domain.devices import RecorderState
from pyscribe.storage.settings import PanelState
from pyscribe.ui.control.layout import PANEL_WIDEST, RAIL_PX
from pyscribe.ui.view.describe import device_marker


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _splitter(env: Env, panel: str) -> ui.splitter:
    return element_of(env.user, f"splitter-{panel}", ui.splitter)


async def test_a_folded_panel_is_a_rail_in_the_next_window_too(env: Env) -> None:
    env.user.find(marker="collapse-recordings").click()
    await settle(env)

    assert env.controller.layout.panel("recordings") == PanelState(width=288, open=False)
    await env.user.open("/")
    await settle(env)
    assert has_marker(env.user, "expand-recordings")
    assert not has_marker(env.user, "collapse-recordings")
    assert (
        _splitter(env, "recordings").value,
        "disable" in _splitter(env, "recordings").props,
    ) == (
        RAIL_PX,
        True,
    )

    env.user.find(marker="expand-recordings").click()
    await settle(env)
    assert has_marker(env.user, "collapse-recordings")
    assert _splitter(env, "recordings").value == 288
    assert env.controller.layout.panel("recordings").open


async def test_a_panel_dragged_wider_keeps_its_width_within_the_limit(env: Env) -> None:
    env.user.find(marker="splitter-recorder").trigger("update:model-value", 1000)
    await settle(env)

    assert env.controller.layout.panel("recorder") == PanelState(width=PANEL_WIDEST, open=True)
    await env.user.open("/")
    await settle(env)
    assert _splitter(env, "recorder").value == PANEL_WIDEST


async def test_a_window_that_opens_changes_no_settings(env: Env) -> None:
    env.settings_store.path.unlink()

    await env.user.open("/")
    await settle(env)

    assert not env.settings_store.path.exists()


async def test_the_folded_recorder_still_starts_and_stops_a_recording(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    env.user.find(marker="collapse-recorder").click()
    await settle(env)

    rail = element_of(env.user, "rail-record", ui.button)
    assert _rail_says(rail) == ("Record", "Record", "")

    env.user.find(marker="rail-record").click()
    await settle(env)
    assert env.controller.recording.status().state is RecorderState.RECORDING
    assert _rail_says(rail) == ("Stop", "Stop", "stop")
    env.clock.advance(65.0)
    await until(env, lambda: marked(env.user, "clock", ui.label).text == "1:05")
    env.user.find(marker="expand-recorder").click()
    await settle(env)
    assert is_enabled(env.user, "pause")
    env.user.find(marker="collapse-recorder").click()
    await settle(env)

    env.user.find(marker="rail-record").click()
    await settle(env)
    assert env.controller.recording.status().state is RecorderState.IDLE
    assert _rail_says(rail) == ("Record", "Record", "")


def _rail_says(rail: ui.button) -> tuple[str, str, str]:
    [tip] = [e for e in rail.descendants() if isinstance(e, ui.tooltip)]
    [glyph] = [e for e in rail.descendants() if "ps-dot-rec" in e.classes]
    return (
        str(rail.props["aria-label"]),
        tip.text,
        " ".join(c for c in glyph.classes if c == "stop"),
    )


async def test_the_rail_opens_and_closes_the_settings(env: Env) -> None:
    env.user.find(marker="collapse-recorder").click()
    await settle(env)

    env.user.find(marker="rail-settings").click()
    await sees(env.user, marker="settings-view")
    env.user.find(marker="rail-settings").click()
    await settle(env)
    assert not has_marker(env.user, "settings-view")


@pytest.mark.parametrize(
    ("panel", "icon"), [("recordings", "sym_o_dock_to_left"), ("recorder", "sym_o_dock_to_right")]
)
async def test_a_panel_toggle_shows_a_window_with_its_panel_on_that_side(
    env: Env, panel: str, icon: str
) -> None:
    folding = element_of(env.user, f"collapse-{panel}", ui.button)
    env.user.find(marker=f"collapse-{panel}").click()
    await settle(env)

    unfolding = element_of(env.user, f"expand-{panel}", ui.button)
    assert (folding.props["icon"], unfolding.props["icon"]) == (icon, icon)
    assert "-scale-x-100" not in unfolding.classes
