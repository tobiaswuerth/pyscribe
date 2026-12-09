"""The lanes of a recording under way: one per device, moving with what each one records."""

from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import (
    MIC,
    Env,
    echo_play,
    element_of,
    has_marker,
    page_env,
    settle,
    start_recording,
    until,
)

from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.lanes import LANE_COLUMNS, LANE_HEIGHT, lane_path, level


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def _wave(env: Env) -> str:
    return str(element_of(env.user, f"lane-wave:{device_marker(MIC.id)}", ui.element).props["d"])


def _columns_drawn(env: Env, count: int) -> bool:
    return _wave(env).count("M") == count


def _record(env: Env, seconds: int) -> None:
    for _ in range(seconds * 10):
        env.clock.advance(0.1)
        env.backend.emit(MIC.id, 0.1, at=env.clock.now())
        env.recorder.pump()


async def test_a_recording_shows_a_lane_per_device_that_moves_with_its_audio(env: Env) -> None:
    await start_recording(env)
    await env.user.should_see(marker=f"lane:{device_marker(MIC.id)}")
    await env.user.should_see("Mic A")
    before = _wave(env)

    _record(env, 1)

    await until(lambda: _wave(env) != before, deadline_s=5)
    assert _wave(env).count("M") == 4  # 240 columns for a minute: four for the second recorded


async def test_a_paused_recording_keeps_its_lanes_still(env: Env) -> None:
    await start_recording(env)
    _record(env, 1)
    await until(lambda: _wave(env).count("M") == 4, deadline_s=5)
    env.user.find(marker="pause").click()
    await settle()

    _record(env, 1)
    await settle()

    assert _wave(env).count("M") == 4


async def test_the_lanes_go_when_the_recording_stops(env: Env) -> None:
    await start_recording(env)
    await env.user.should_see(marker="lanes")

    env.user.find(marker="stop").click()
    await settle()

    await until(lambda: not has_marker(env.user, "lanes"), deadline_s=5)


def test_loudness_is_drawn_on_a_decibel_scale() -> None:
    assert level(0.0) == 0.0
    assert level(1.0) == 1.0
    assert level(0.001) == 0.0  # -60 dB: the floor
    assert level(0.1) == pytest.approx(2 / 3)  # -20 dB


def test_silence_is_a_flat_line_and_a_loud_column_spans_the_lane() -> None:
    quiet, loud = lane_path([0.0]), lane_path([1.0])

    assert quiet == f"M0.5 {LANE_HEIGHT / 2 - 0.5:g}V{LANE_HEIGHT / 2 + 0.5:g}"
    assert loud == f"M0.5 0V{LANE_HEIGHT:g}"
    assert lane_path([]) == ""


def test_two_columns_are_drawn_side_by_side_and_full_scale_is_the_top() -> None:
    assert lane_path([1.0, 2.0]) == f"M0.5 0V{LANE_HEIGHT:g}M1.5 0V{LANE_HEIGHT:g}"
    assert level(2.0) == 1.0


async def test_a_lane_is_a_line_at_silence_under_its_wave(env: Env) -> None:
    await start_recording(env)
    marker = device_marker(MIC.id)
    await env.user.should_see(marker=f"lane:{marker}")

    svg = element_of(env.user, f"lane:{marker}", ui.element)
    axis, wave = svg.default_slot.children

    middle = f"{LANE_HEIGHT / 2:g}"
    assert (svg.tag, axis.tag, wave.tag) == ("svg", "line", "path")
    assert (list(svg.classes), list(axis.classes), list(wave.classes)) == (
        ["lane"],
        ["lane-axis"],
        ["lane-wave"],
    )
    assert svg.props["viewBox"] == f"0 0 {LANE_COLUMNS} {LANE_HEIGHT}"
    assert svg.props["preserveAspectRatio"] == "none"
    assert [axis.props[name] for name in ("x1", "y1", "x2", "y2")] == [
        "0",
        middle,
        str(LANE_COLUMNS),
        middle,
    ]
    assert axis.props["vector-effect"] == wave.props["vector-effect"] == "non-scaling-stroke"
    assert wave.props["d"] == ""  # nothing recorded yet


async def test_a_lane_keeps_moving_as_the_recording_goes_on(env: Env) -> None:
    await start_recording(env)

    for seconds in (1, 2, 3):
        _record(env, 1)
        await until(partial(_columns_drawn, env, 4 * seconds), deadline_s=5)
