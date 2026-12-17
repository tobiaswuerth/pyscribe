import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    hides,
    label_texts,
    page_env,
    sees,
    select_run,
    settle,
)

from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.view.part_cuts import SELECT_EVENT


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def _playable(env: Env) -> tuple[str, float]:
    info = add_run(env, 1, audio=10)
    await select_run(env, info.id)
    return info.id, info.duration_s


async def _marked(env: Env, run_id: str, start: float, end: float) -> None:
    env.user.find(marker=f"wave:{run_id}").trigger(SELECT_EVENT, [start, end])
    await settle(env)


async def test_a_part_marked_on_the_wave_is_cut_shaded_and_skipped(env: Env) -> None:
    run_id, duration = await _playable(env)
    await _marked(env, run_id, 0.2, 0.5)
    await sees(
        env.user, f"{format_duration(duration * 0.2)} \u2013 {format_duration(duration * 0.5)}"
    )

    env.user.find(marker=f"cut:{run_id}").click()
    await settle(env)

    cut = Cut(start_s=duration * 0.2, end_s=duration * 0.5)
    assert env.store.load_info(run_id).cuts == (cut,)
    wave = element_of(env.user, f"wave:{run_id}", ui.element)
    [shade] = [e for e in wave.descendants() if "cut" in e.classes]
    assert (shade.props["x"], shade.props["width"]) == ("20%", "30%")
    audio = element_of(env.user, f"audio:{run_id}", ui.audio)
    assert json.loads(str(audio.props["data-cuts"])) == [[cut.start_s, cut.end_s]]


async def test_a_part_marked_can_be_kept_after_all(env: Env) -> None:
    run_id, _ = await _playable(env)
    await _marked(env, run_id, 0.2, 0.5)

    env.user.find(marker=f"keep:{run_id}").click()
    await settle(env)

    assert not has_marker(env.user, f"cut:{run_id}")
    assert env.store.load_info(run_id).cuts == ()


async def test_a_part_cut_can_be_restored(env: Env) -> None:
    run_id, _ = await _playable(env)
    await _marked(env, run_id, 0.2, 0.5)
    env.user.find(marker=f"cut:{run_id}").click()
    await settle(env)

    env.user.find(marker=f"restore:{run_id}:0").click()
    await settle(env)

    assert env.store.load_info(run_id).cuts == ()
    await hides(env.user, "Restore")


async def test_the_record_step_says_how_much_is_cut(env: Env) -> None:
    run_id, duration = await _playable(env)
    await _marked(env, run_id, 0.0, 0.5)

    env.user.find(marker=f"cut:{run_id}").click()
    await settle(env)

    assert f"{format_duration(duration)} · {format_duration(duration / 2)} cut" in label_texts(
        env.user
    )


async def test_a_part_too_short_to_cut_says_so(env: Env) -> None:
    run_id, _ = await _playable(env)
    await _marked(env, run_id, 0.5, 0.5)

    env.user.find(marker=f"cut:{run_id}").click()
    await settle(env)

    assert env.user.notify.contains("at least half a second")
    assert env.store.load_info(run_id).cuts == ()


async def test_the_audio_plays_on_through_a_cut_and_its_restoring(env: Env) -> None:
    run_id, duration = await _playable(env)
    audio = element_of(env.user, f"audio:{run_id}", ui.audio)
    env.user.find(marker=f"play:{run_id}").click()
    await _marked(env, run_id, 0.2, 0.5)

    env.user.find(marker=f"cut:{run_id}").click()
    await settle(env)
    cut = [[duration * 0.2, duration * 0.5]]
    assert json.loads(str(audio.props["data-cuts"])) == cut
    env.user.find(marker=f"restore:{run_id}:0").click()
    await settle(env)

    assert element_of(env.user, f"audio:{run_id}", ui.audio) is audio
    assert element_of(env.user, f"play:{run_id}", ui.button).props["icon"] == "pause"
    assert json.loads(str(audio.props["data-cuts"])) == []
    wave = element_of(env.user, f"wave:{run_id}", ui.element)
    assert not [e for e in wave.descendants() if "cut" in e.classes]


async def test_a_part_marked_stays_marked_while_the_recording_is_redrawn(env: Env) -> None:
    run_id, _ = await _playable(env)
    await _marked(env, run_id, 0.2, 0.5)

    env.controller.actions.set_title(run_id, "Weekly sync")
    await settle(env)

    assert has_marker(env.user, f"cut:{run_id}")


async def test_a_recording_opened_with_parts_cut_plays_around_them(env: Env) -> None:
    info = add_run(env, 1, audio=10)
    env.controller.cuts.cut(info.id, 60.0, 120.0)

    await select_run(env, info.id)

    audio = element_of(env.user, f"audio:{info.id}", ui.audio)
    assert json.loads(str(audio.props["data-cuts"])) == [[60.0, 120.0]]


@pytest.mark.parametrize("sent", ["05", "nonsense", None, 3, [0.1], {"a": 1}])
async def test_a_mark_that_is_no_span_marks_nothing(
    env: Env, sent: object, caplog: pytest.LogCaptureFixture
) -> None:
    run_id, _ = await _playable(env)

    env.user.find(marker=f"wave:{run_id}").trigger(SELECT_EVENT, sent)
    await settle(env)

    assert not has_marker(env.user, f"cut:{run_id}")
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


async def test_a_mark_backwards_or_past_the_wave_marks_the_part_within_it(env: Env) -> None:
    run_id, duration = await _playable(env)

    await _marked(env, run_id, 0.5, -3)

    await sees(env.user, f"0:00 \u2013 {format_duration(duration * 0.5)}")


async def test_a_recording_of_unknown_length_shows_no_part_cut(env: Env) -> None:
    info = add_run(env, 1, audio=10)
    cut = (Cut(start_s=1.0, end_s=2.0),)
    env.store.save_info(info.model_copy(update={"duration_s": 0.0, "cuts": cut}))

    await select_run(env, info.id)

    wave = element_of(env.user, f"wave:{info.id}", ui.element)
    assert not [e for e in wave.descendants() if "cut" in e.classes]
    assert has_marker(env.user, f"speed:{info.id}")


async def test_a_cut_past_the_end_counts_only_its_part_within_the_recording(env: Env) -> None:
    info = add_run(env, 1, audio=10)
    past = (Cut(start_s=info.duration_s - 25, end_s=1e9),)
    env.store.save_info(info.model_copy(update={"cuts": past}))

    await select_run(env, info.id)

    await sees(env.user, f"{format_duration(info.duration_s)} \u00b7 0:25 cut")
