import logging
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from editor_checks import SLOP, dragged, editing, lane, pressed, readout
from nicegui import ui
from ui_harness import (
    Env,
    echo_play,
    element_of,
    page_env,
    settle,
)

from pyscribe.ui.view.wave_script import (
    CLEAR,
    FOLLOW,
    GRAB,
    MOVE,
    NAV_MOVE,
    NAV_PRESS,
    NUDGE,
    PRESS,
    RELEASE,
    SCROLL,
    ZOOM,
)


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_zooming_shows_a_part_and_fit_the_whole_recording(env: Env) -> None:
    run_id = await editing(env)

    await pressed(env, f"zoom-in:{run_id}")
    assert readout(env, run_id) == "Showing 15:31.2 \u2013 46:33.7"
    lane(env, run_id, ZOOM, [0.5, 0.0])
    await settle(env)
    assert readout(env, run_id) == "Showing 15:31.2 \u2013 31:02.5"
    lane(env, run_id, SCROLL, -10.0)
    await settle(env)
    assert readout(env, run_id) == "Showing 0:00.0 \u2013 15:31.2"
    await pressed(env, f"fit:{run_id}")

    assert readout(env, run_id) == "Showing 0:00.0 \u2013 1:02:05.0"


async def test_the_ruler_marks_round_times_of_the_part_shown(env: Env) -> None:
    run_id = await editing(env)

    ruler = element_of(env.user, f"ruler:{run_id}", ui.element)
    ticks = [e.text for e in ruler.descendants() if isinstance(e, ui.label)]

    assert ticks == ["0:00", "10:00", "20:00", "30:00", "40:00", "50:00", "1:00:00"]


async def test_the_overview_moves_stretches_and_jumps_the_window(env: Env) -> None:
    run_id = await editing(env)
    await pressed(env, f"zoom-in:{run_id}")
    nav = env.user.find(marker=f"nav:{run_id}")

    nav.trigger(NAV_PRESS, ["pan", 0.5])
    nav.trigger(NAV_MOVE, 0.6)
    await settle(env)
    assert readout(env, run_id) == "Showing 21:43.7 \u2013 52:46.2"
    nav.trigger(NAV_PRESS, ["end", 0.85])
    nav.trigger(NAV_MOVE, 0.9)
    await settle(env)
    assert readout(env, run_id) == "Showing 21:43.7 \u2013 55:52.5"
    nav.trigger(NAV_PRESS, ["start", 0.35])
    nav.trigger(NAV_MOVE, 0.5)
    await settle(env)
    assert readout(env, run_id) == "Showing 31:02.5 \u2013 55:52.5"
    nav.trigger(NAV_PRESS, ["jump", 0.1])
    await settle(env)
    assert readout(env, run_id) == "Showing 0:00.0 \u2013 24:50.0"
    nav.trigger(NAV_PRESS, ["draw", 0.4])
    nav.trigger(NAV_MOVE, 0.2)
    await settle(env)

    assert readout(env, run_id) == "Showing 12:25.0 \u2013 24:50.0"


async def test_the_window_follows_the_audio_as_it_plays(env: Env) -> None:
    run_id = await editing(env)
    await pressed(env, f"zoom-in:{run_id}")

    lane(env, run_id, FOLLOW, 2800.0)
    await settle(env)

    assert readout(env, run_id) == "Showing 31:02.5 \u2013 1:02:05.0"


@pytest.mark.parametrize(
    ("event", "sent"),
    [
        (PRESS, "05"),
        (PRESS, [0.1, "yes", 0.0]),
        (PRESS, [float("nan"), False, 0.0]),
        (MOVE, None),
        (RELEASE, {"a": 1}),
        (GRAB, 2),
        (GRAB, True),
        (NUDGE, [0, "a"]),
        (NUDGE, [5, 1.0]),
        (ZOOM, [0.0, 0.5]),
        (ZOOM, [-1.0, 0.5]),
        (SCROLL, "far"),
        (FOLLOW, [1]),
    ],
)
async def test_a_report_the_page_script_never_sends_changes_nothing(
    env: Env, event: str, sent: object, caplog: pytest.LogCaptureFixture
) -> None:
    run_id = await editing(env)

    lane(env, run_id, event, sent)
    await settle(env)

    assert readout(env, run_id) == "Showing 0:00.0 \u2013 1:02:05.0"
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.parametrize("sent", [["sideways", 0.5], ["pan", "x"], [0.5], None])
async def test_an_overview_report_the_script_never_sends_changes_nothing(
    env: Env, sent: object
) -> None:
    run_id = await editing(env)

    nav = env.user.find(marker=f"nav:{run_id}")
    nav.trigger(NAV_PRESS, sent)
    nav.trigger(NAV_MOVE, 0.9)
    await settle(env)

    assert readout(env, run_id) == "Showing 0:00.0 \u2013 1:02:05.0"


async def test_zooming_in_on_a_selection_keeps_it_in_the_middle_and_rules_the_part_shown(
    env: Env,
) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.4, 0.5)

    await pressed(env, f"zoom-in:{run_id}")
    lane(env, run_id, CLEAR, None)
    await settle(env)

    assert readout(env, run_id) == "Showing 12:25.0 \u2013 43:27.5"
    ruler = element_of(env.user, f"ruler:{run_id}", ui.element)
    ticks = [e.text for e in ruler.descendants() if isinstance(e, ui.label)]
    assert ticks == ["15:00", "20:00", "25:00", "30:00", "35:00", "40:00"]


@pytest.mark.parametrize(("event", "sent"), [(NUDGE, [0, True]), (GRAB, True), (GRAB, False)])
async def test_a_true_or_false_is_no_number_for_an_edge_or_a_time(
    env: Env, event: str, sent: object
) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)

    lane(env, run_id, event, sent)
    lane(env, run_id, MOVE, 0.9)
    lane(env, run_id, RELEASE, 0.9)
    await settle(env)

    assert readout(env, run_id).startswith("12:25.0 \u2013 31:02.5")


async def test_a_press_moved_less_than_four_pixels_is_a_click(env: Env) -> None:
    run_id = await editing(env)

    lane(env, run_id, PRESS, [0.2, False, SLOP])
    lane(env, run_id, MOVE, 0.2002)
    lane(env, run_id, RELEASE, 0.2002)
    await settle(env)

    assert readout(env, run_id).startswith("Cursor at 12:25.")
