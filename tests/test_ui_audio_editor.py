import json
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from editor_checks import SLOP, clicked, dragged, editing, lane, parts, pressed, readout
from fake_services import Hold
from hang_guards import poll
from nicegui import run, ui
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    is_enabled,
    label_texts,
    page_env,
    sees,
    select_run,
    settle,
    shows,
    until,
)

from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.view.wave_script import (
    CLEAR,
    GRAB,
    MOVE,
    NUDGE,
    PRESS,
    RELEASE,
)


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_the_pen_beside_the_speed_opens_the_editor_on_the_whole_recording(env: Env) -> None:
    run_id = await editing(env)

    assert readout(env, run_id) == "Showing 0:00.0 \u2013 1:02:05.0"
    assert has_marker(env.user, f"editor:{run_id}")
    assert not is_enabled(env.user, f"exclude:{run_id}")
    assert not is_enabled(env.user, f"include:{run_id}")


async def test_the_window_shows_excluded_parts_but_offers_no_editing(env: Env) -> None:
    info = add_run(env, 1, audio=10)
    env.store.save_info(info.model_copy(update={"cuts": (Cut(start_s=745.0, end_s=1862.5),)}))

    await select_run(env, info.id)

    assert parts(env, f"wave:{info.id}") == [("excluded", "20.000%")]
    audio = element_of(env.user, f"audio:{info.id}", ui.audio)
    assert json.loads(str(audio.props["data-cuts"])) == [[745.0, 1862.5]]
    assert not has_marker(env.user, f"exclude:{info.id}")
    await sees(env.user, f"{format_duration(info.duration_s)} \u00b7 18:37 excluded")


async def test_a_part_dragged_across_and_excluded_is_saved_and_shown_everywhere(env: Env) -> None:
    run_id = await editing(env)

    await dragged(env, run_id, 0.2, 0.5)
    assert readout(env, run_id) == (
        "12:25.0 \u2013 31:02.5 \u00b7 18:37.5 selected, plays in a loop"
    )
    await pressed(env, f"exclude:{run_id}")

    assert readout(env, run_id).startswith("Showing")
    assert parts(env, f"lane:{run_id}") == [("excluded", "20.000%")]
    assert env.store.load_info(run_id).cuts == ()
    await pressed(env, f"save-edit:{run_id}")

    assert env.store.load_info(run_id).cuts == (Cut(start_s=745.0, end_s=1862.5),)
    assert not has_marker(env.user, f"editor:{run_id}")
    assert parts(env, f"wave:{run_id}") == [("excluded", "20.000%")]
    assert "1:02:05 \u00b7 18:37 excluded" in label_texts(env.user)


async def test_including_a_part_of_an_excluded_one_takes_it_back(env: Env) -> None:
    run_id = await editing(env, (Cut(start_s=745.0, end_s=1862.5),))

    await dragged(env, run_id, 0.3, 0.4)
    await pressed(env, f"include:{run_id}")
    await pressed(env, f"save-edit:{run_id}")

    assert env.store.load_info(run_id).cuts == (
        Cut(start_s=745.0, end_s=1117.5),
        Cut(start_s=1490.0, end_s=1862.5),
    )


async def test_cancel_keeps_what_was_saved_and_asks_before_dropping_changes(env: Env) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)
    await pressed(env, f"exclude:{run_id}")

    await pressed(env, f"cancel-edit:{run_id}")
    await sees(env.user, "Discard your changes to the audio?")
    await pressed(env, f"keep-editing:{run_id}")
    assert not shows(env.user, "Discard your changes to the audio?")
    assert has_marker(env.user, f"save-edit:{run_id}")
    await pressed(env, f"close-editor:{run_id}")
    await pressed(env, f"discard:{run_id}")

    assert not has_marker(env.user, f"editor:{run_id}")
    assert env.store.load_info(run_id).cuts == ()


async def test_cancel_without_changes_closes_at_once(env: Env) -> None:
    run_id = await editing(env)

    await pressed(env, f"cancel-edit:{run_id}")

    assert not has_marker(env.user, f"editor:{run_id}")


async def test_excluding_all_of_the_recording_says_what_to_do_instead(env: Env) -> None:
    run_id = await editing(env)

    await dragged(env, run_id, 0.0, 1.0)
    await pressed(env, f"exclude:{run_id}")
    unreadable = element_of(env.user, f"wave-message:{run_id}", ui.label)
    await until(env, lambda: bool(unreadable.text))

    message = element_of(env.user, f"edit-message:{run_id}", ui.label).text
    assert message.startswith("Leave some of the recording uncut")
    assert parts(env, f"lane:{run_id}") == [("selected", "0.000%")]


async def test_a_part_too_short_to_exclude_says_so(env: Env) -> None:
    run_id = await editing(env)

    lane(env, run_id, PRESS, [0.2, False, 0.00001])
    lane(env, run_id, RELEASE, 0.2001)
    await settle(env)
    await pressed(env, f"exclude:{run_id}")

    assert "at least half a second" in element_of(env.user, f"edit-message:{run_id}", ui.label).text


async def test_a_click_places_the_cursor_and_a_shift_click_selects_up_to_it(env: Env) -> None:
    run_id = await editing(env)

    await clicked(env, run_id, 0.1)
    assert readout(env, run_id) == "Cursor at 6:12.5"
    await clicked(env, run_id, 0.3, shift=True)

    assert readout(env, run_id).startswith("6:12.5 \u2013 18:37.5 \u00b7 12:25.0 selected")


async def test_an_edge_dragged_or_moved_by_keys_changes_the_selection(env: Env) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)

    lane(env, run_id, GRAB, 1)
    lane(env, run_id, MOVE, 0.6)
    lane(env, run_id, RELEASE, 0.6)
    lane(env, run_id, NUDGE, [0, -0.5])
    await settle(env)

    assert readout(env, run_id).startswith("12:24.5 \u2013 37:15.0")


async def test_a_double_click_or_unselect_clears_the_selection(env: Env) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)

    lane(env, run_id, CLEAR, None)
    await settle(env)
    assert readout(env, run_id).startswith("Showing")
    await dragged(env, run_id, 0.2, 0.5)
    await pressed(env, f"unselect:{run_id}")

    assert readout(env, run_id).startswith("Showing")
    assert not is_enabled(env.user, f"unselect:{run_id}")


async def test_a_selection_plays_in_a_loop_and_excluded_parts_are_skipped_on_request(
    env: Env,
) -> None:
    run_id = await editing(env, (Cut(start_s=100.0, end_s=200.0),))
    audio = element_of(env.user, f"editor-audio:{run_id}", ui.audio)
    assert json.loads(str(audio.props["data-cuts"])) == []

    await dragged(env, run_id, 0.2, 0.5)
    assert json.loads(str(audio.props["data-loop"])) == [745.0, 1862.5]
    await pressed(env, f"exclude:{run_id}")
    assert audio.props["data-loop"] == ""
    element_of(env.user, f"skip:{run_id}", ui.checkbox).set_value(True)
    await settle(env)

    assert json.loads(str(audio.props["data-cuts"])) == [[100.0, 200.0], [745.0, 1862.5]]


async def test_the_editor_plays_pauses_and_goes_faster(env: Env) -> None:
    run_id = await editing(env)

    await pressed(env, f"edit-play:{run_id}")
    assert element_of(env.user, f"edit-play:{run_id}", ui.button).props["icon"] == "pause"
    await pressed(env, f"back:{run_id}")
    await pressed(env, f"forward:{run_id}")
    await pressed(env, f"edit-speed:{run_id}")

    assert element_of(env.user, f"edit-speed:{run_id}", ui.button).text == "1.5\u00d7"
    env.user.find(marker=f"editor-audio:{run_id}").trigger("ended")
    await settle(env)
    assert element_of(env.user, f"edit-play:{run_id}", ui.button).props["icon"] == "play_arrow"


async def test_the_editor_stays_open_with_its_changes_while_the_page_redraws(env: Env) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)
    await pressed(env, f"exclude:{run_id}")

    env.controller.actions.set_title(run_id, "Weekly sync")
    await settle(env)

    assert parts(env, f"lane:{run_id}") == [("excluded", "20.000%")]


async def _with_sound(env: Env) -> str:
    info = add_run(env, 1, audio=10)
    track = env.store.folders.run_dir(info.id) / info.tracks[0].file
    rate = 16_000
    sf.write(track, np.full(rate * 2, 0.5, dtype=np.float32), rate, format="WAV")
    env.store.save_info(info.model_copy(update={"duration_s": 2.0}))
    await select_run(env, info.id)
    return info.id


def _wave(env: Env, marker: str) -> list[ui.element]:
    box = element_of(env.user, marker, ui.element)
    return [e for e in box.descendants() if e.tag == "path"]


async def test_the_wave_of_the_audio_is_drawn_in_the_editor(env: Env) -> None:
    run_id = await _with_sound(env)

    await pressed(env, f"edit-audio:{run_id}")

    paths = _wave(env, f"lane:{run_id}")
    await until(env, lambda: all(path.props.get("d") for path in paths))
    assert len(paths) == 4
    assert all(str(path.props["d"]).count("M") == 1600 for path in paths)


async def test_an_editor_closed_while_the_audio_is_read_draws_no_wave(env: Env) -> None:
    run_id = await _with_sound(env)
    await until(env, lambda: all(path.props.get("d") for path in _wave(env, f"wave:{run_id}")))
    reading = Hold()
    env.store.switches.before_reading_audio = reading.block
    await pressed(env, f"edit-audio:{run_id}")
    await poll(reading.started.is_set)
    paths = _wave(env, f"lane:{run_id}")

    await pressed(env, f"cancel-edit:{run_id}")
    reading.release.set()
    await run.io_bound(env.controller.playback.envelope, run_id)
    await settle(env)

    assert [path.props.get("d") for path in paths] == ["", "", "", ""]


async def test_audio_that_cannot_be_read_leaves_the_editor_working_without_a_wave(
    env: Env,
) -> None:
    run_id = await editing(env)

    message = element_of(env.user, f"wave-message:{run_id}", ui.label)
    await until(env, lambda: message.text.startswith("The wave cannot be shown"))
    await dragged(env, run_id, 0.2, 0.5)
    assert is_enabled(env.user, f"exclude:{run_id}")


async def test_a_recording_of_unknown_length_offers_no_editor(env: Env) -> None:
    info = add_run(env, 1, audio=10)
    env.store.save_info(info.model_copy(update={"duration_s": 0.0}))

    await select_run(env, info.id)

    assert has_marker(env.user, f"speed:{info.id}")
    assert not has_marker(env.user, f"edit-audio:{info.id}")


async def test_a_save_that_fails_says_why_and_keeps_the_editor_open(env: Env) -> None:
    run_id = await editing(env)
    await dragged(env, run_id, 0.2, 0.5)
    await pressed(env, f"exclude:{run_id}")
    (env.store.folders.run_dir(run_id) / "recording.json").write_text("{", encoding="utf-8")

    await pressed(env, f"save-edit:{run_id}")

    assert has_marker(env.user, f"editor:{run_id}")
    assert env.user.notify.contains("recording.json")


async def test_playback_waits_for_a_selection_to_be_let_go_before_it_loops_there(env: Env) -> None:
    run_id = await editing(env)
    audio = element_of(env.user, f"editor-audio:{run_id}", ui.audio)

    lane(env, run_id, PRESS, [0.2, False, SLOP])
    lane(env, run_id, MOVE, 0.5)
    await settle(env)
    held = audio.props["data-loop"]
    lane(env, run_id, RELEASE, 0.5)
    await settle(env)

    assert held == ""
    assert audio.props["data-loop"] != ""


async def test_parts_changed_elsewhere_while_editing_are_not_saved_over(env: Env) -> None:
    run_id = await editing(env)
    env.controller.cuts.save(run_id, (Cut(start_s=1.0, end_s=2.0),), before=())
    await dragged(env, run_id, 0.2, 0.5)
    await pressed(env, f"exclude:{run_id}")

    await pressed(env, f"save-edit:{run_id}")

    assert has_marker(env.user, f"editor:{run_id}")
    assert env.user.notify.contains("changed in another window")
    assert env.store.load_info(run_id).cuts == (Cut(start_s=1.0, end_s=2.0),)
