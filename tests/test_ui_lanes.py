from collections.abc import AsyncIterator
from functools import partial
from pathlib import Path

import pytest
from nicegui import ui
from samples import MIC
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    page_env,
    sees,
    settle,
    start_recording,
    until,
)

from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.lanes import LANE_COLUMNS, LANE_HEIGHT, lane_path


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
    await sees(env.user, marker=f"lane:{device_marker(MIC.id)}")
    await sees(env.user, "Mic A")
    before = _wave(env)

    _record(env, 1)

    await until(env, lambda: _wave(env) != before)
    assert _wave(env).count("M") == 4


async def test_a_paused_recording_keeps_its_lanes_still(env: Env) -> None:
    await start_recording(env)
    _record(env, 1)
    await until(env, lambda: _wave(env).count("M") == 4)
    env.user.find(marker="pause").click()
    await settle(env)

    _record(env, 1)
    await settle(env)

    assert _wave(env).count("M") == 4
    lane = element_of(env.user, f"lane:{device_marker(MIC.id)}", ui.element)
    assert lane.classes == ["ps-lane", "still"]
    env.user.find(marker="pause").click()
    await until(env, lambda: lane.classes == ["ps-lane"])


async def test_the_lanes_go_when_the_recording_stops(env: Env) -> None:
    await start_recording(env)
    await sees(env.user, marker="lanes")

    env.user.find(marker="stop").click()
    await settle(env)

    await until(env, lambda: not has_marker(env.user, "lanes"))


def test_loudness_is_drawn_on_a_decibel_scale() -> None:
    middle = LANE_HEIGHT / 2
    at_the_floor, two_thirds_up = lane_path([10 ** (-60 / 20)]), lane_path([10 ** (-20 / 20)])

    assert at_the_floor == f"M0.5 {middle - 0.5:g}V{middle + 0.5:g}"
    assert two_thirds_up == f"M0.5 {middle - middle * 2 / 3:g}V{middle + middle * 2 / 3:g}"


def test_silence_is_a_flat_line_and_a_loud_column_spans_the_lane() -> None:
    quiet, loud = lane_path([0.0]), lane_path([1.0])

    assert quiet == f"M0.5 {LANE_HEIGHT / 2 - 0.5:g}V{LANE_HEIGHT / 2 + 0.5:g}"
    assert loud == f"M0.5 0V{LANE_HEIGHT:g}"
    assert lane_path([]) == ""


def test_two_columns_are_drawn_side_by_side_and_full_scale_is_the_top() -> None:
    assert lane_path([1.0, 2.0]) == f"M0.5 0V{LANE_HEIGHT:g}M1.5 0V{LANE_HEIGHT:g}"


async def test_a_lane_is_a_line_at_silence_under_its_wave(env: Env) -> None:
    await start_recording(env)
    marker = device_marker(MIC.id)
    await sees(env.user, marker=f"lane:{marker}")

    svg = element_of(env.user, f"lane:{marker}", ui.element)
    axis, wave = svg.default_slot.children

    middle = f"{LANE_HEIGHT / 2:g}"
    assert (svg.tag, axis.tag, wave.tag) == ("svg", "line", "path")
    assert (list(svg.classes), list(axis.classes), list(wave.classes)) == (["ps-lane"], [], [])
    assert svg.props["viewBox"] == f"0 0 {LANE_COLUMNS} {LANE_HEIGHT}"
    assert svg.props["preserveAspectRatio"] == "none"
    assert [axis.props[name] for name in ("x1", "y1", "x2", "y2")] == [
        "0",
        middle,
        str(LANE_COLUMNS),
        middle,
    ]
    assert axis.props["vector-effect"] == wave.props["vector-effect"] == "non-scaling-stroke"
    assert wave.props["d"] == ""


async def test_a_lane_keeps_moving_as_the_recording_goes_on(env: Env) -> None:
    await start_recording(env)

    for seconds in (1, 2, 3):
        _record(env, 1)
        await until(env, partial(_columns_drawn, env, 4 * seconds))
