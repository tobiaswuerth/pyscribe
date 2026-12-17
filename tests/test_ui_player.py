from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from nicegui import ui
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    labels_in,
    page_env,
    reload_folder,
    sees,
    select_run,
    settle,
    until,
)

from pyscribe.domain.notes import RunNotes
from pyscribe.domain.transcript import format_duration
from pyscribe.ui.theme import CSS
from pyscribe.ui.view.wave import WAVE_HEIGHT, wave_path


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


def test_the_wave_is_scaled_to_its_loudest_part_and_never_vanishes() -> None:
    assert wave_path([0.0, 0.25, 0.5]) == "M0.5 12V14M1.5 6.5V19.5M2.5 0V26"
    assert wave_path([0.0, 0.0]) == "M0.5 12V14M1.5 12V14"
    assert wave_path([]) == ""
    assert WAVE_HEIGHT == 26


async def _with_audio(env: Env, *, readable: bool = True) -> str:
    info = add_run(env, 1, audio=10)
    track = env.store.folders.run_dir(info.id) / info.tracks[0].file
    if readable:
        loud_then_quiet = np.concatenate([np.full(8_000, 0.5), np.zeros(8_000)]).astype(np.float32)
        sf.write(track, loud_then_quiet, 16_000, format="WAV")
    await select_run(env, info.id)
    return info.id


def _path(env: Env, run_id: str, part: str) -> ui.element:
    wave = element_of(env.user, f"wave:{run_id}", ui.element)
    [path] = [e for e in wave.descendants() if part in e.classes]
    return path


async def test_a_recording_shows_the_wave_of_its_audio(env: Env) -> None:
    run_id = await _with_audio(env)

    await until(env, lambda: bool(_path(env, run_id, "included").props.get("d")))

    drawn = str(_path(env, run_id, "included").props["d"])
    assert drawn.startswith("M0.5 0V26")
    assert drawn.endswith("V14")
    assert _path(env, run_id, "played").props["d"] == drawn


async def test_audio_that_cannot_be_read_still_gets_its_player(env: Env) -> None:
    run_id = await _with_audio(env, readable=False)
    await settle(env)

    assert has_marker(env.user, f"play:{run_id}")
    assert not _path(env, run_id, "included").props.get("d")


async def test_play_pause_and_the_end_change_the_button(env: Env) -> None:
    run_id = await _with_audio(env)
    button = element_of(env.user, f"play:{run_id}", ui.button)

    env.user.find(marker=f"play:{run_id}").click()
    assert button.props["icon"] == "pause"
    env.user.find(marker=f"play:{run_id}").click()
    assert button.props["icon"] == "play_arrow"

    env.user.find(marker=f"wave:{run_id}").trigger("click", 0.5)
    assert button.props["icon"] == "pause"
    env.user.find(marker=f"wave:{run_id}").trigger("click", 1.5)
    assert button.props["icon"] == "pause"
    env.user.find(marker=f"audio:{run_id}").trigger("ended")
    assert button.props["icon"] == "play_arrow"


async def test_a_click_on_the_wave_shows_the_time_it_plays_from(env: Env) -> None:
    run_id = await _with_audio(env)
    duration = env.store.load_info(run_id).duration_s

    shown = []
    for at in (0.25, 1.5, -1):
        env.user.find(marker=f"wave:{run_id}").trigger("click", at)
        played = str(_path(env, run_id, "played").style["clip-path"])
        shown.append((labels_in(env.user, f"player:{run_id}")[0], played))

    assert shown == [
        (format_duration(duration / 4), "inset(0 75.00% 0 0)"),
        (format_duration(duration), "inset(0 0.00% 0 0)"),
        ("0:00", "inset(0 100.00% 0 0)"),
    ]


async def test_audio_that_cannot_be_loaded_puts_the_play_button_back(env: Env) -> None:
    run_id = await _with_audio(env)
    button = element_of(env.user, f"play:{run_id}", ui.button)
    env.user.find(marker=f"play:{run_id}").click()

    env.user.find(marker=f"audio:{run_id}").trigger("error")

    assert button.props["icon"] == "play_arrow"
    await sees(env.user, "The audio of this recording cannot be played.")


async def test_the_player_plays_on_while_the_recording_changes(env: Env) -> None:
    run_id = await _with_audio(env)
    audio = element_of(env.user, f"audio:{run_id}", ui.audio)
    env.user.find(marker=f"play:{run_id}").click()

    env.store.save_notes(run_id, RunNotes(title="Renamed elsewhere"))
    reload_folder(env.user)
    await sees(env.user, "Renamed elsewhere")

    assert element_of(env.user, f"audio:{run_id}", ui.audio) is audio
    assert element_of(env.user, f"play:{run_id}", ui.button).props["icon"] == "pause"


async def test_the_time_and_the_played_part_follow_the_audio(env: Env) -> None:
    run_id = await _with_audio(env)

    env.user.find(marker=f"audio:{run_id}").trigger("timeupdate", 931.25)

    assert labels_in(env.user, f"player:{run_id}")[0] == "15:31"
    assert "inset(0 75.00% 0 0)" in str(_path(env, run_id, "played").style)


async def test_the_speed_goes_round_from_once_to_twice(env: Env) -> None:
    run_id = await _with_audio(env)
    speed = element_of(env.user, f"speed:{run_id}", ui.button)

    shown = []
    for _ in range(3):
        env.user.find(marker=f"speed:{run_id}").click()
        shown.append(speed.text)

    assert shown == ["1.5\u00d7", "2\u00d7", "1\u00d7"]
    assert "ps-speed" in speed.classes
    rule = next(line for line in CSS.splitlines() if line.startswith(".q-btn.ps-speed {"))
    assert "width: 3.4em;" in rule
    assert "background: transparent;" in rule
