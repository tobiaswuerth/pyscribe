"""Recording from the page: start, pause, stop, and what the recording entry says."""

import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import FullDiskWriter
from nicegui import ui
from ui_checks import button_of
from ui_harness import (
    MIC,
    SPEAKERS,
    Env,
    echo_play,
    is_enabled,
    page_env,
    poll,
    settle,
    start_recording,
    until,
)

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState
from pyscribe.ui.theme import BADGES, CSS
from pyscribe.ui.view.describe import device_marker


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_record_stop_transcribe_and_copy(env: Env) -> None:
    user = env.user
    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle()
    assert env.controller.devices.selected == {MIC.id, SPEAKERS.id}

    user.find(marker="start").click()
    await settle()
    await user.should_see("REC")
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    env.clock.advance(3.0)
    env.backend.emit(MIC.id, 3.0, at=env.clock.now())

    user.find(marker="stop").click()
    await settle()
    await until(
        lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.DONE
    )
    await user.should_see("Transcribed")
    info = env.store.load_info(run_id)
    assert [t.label for t in info.tracks] == ["Mic", "System"]

    await user.should_see(marker=f"copy:{run_id}")
    user.find(marker=f"copy:{run_id}").click()
    await settle()
    assert len(env.clipboard.texts) == 1
    assert "] Speaker 1: Hallo aus" in env.clipboard.texts[0]
    assert "] Speaker 2: Hallo aus" in env.clipboard.texts[0]
    assert user.notify.contains("copied")


async def test_pause_and_resume(env: Env) -> None:
    user = env.user
    await start_recording(env)
    await user.should_see("REC")

    user.find(marker="pause").click()
    await settle()
    await user.should_see("PAUSED")
    await user.should_see("Resume")
    user.find(marker="pause").click()
    await settle()
    await user.should_see("Pause")
    user.find(marker="stop").click()
    await settle()
    await user.should_not_see("PAUSED")


async def test_the_entry_of_a_paused_recording_says_paused(env: Env) -> None:
    user = env.user
    run_id = await start_recording(env)

    user.find(marker="pause").click()
    await settle()

    badge = user.find(marker=f"status:{run_id}").elements.pop()
    assert isinstance(badge, ui.badge)
    assert badge.text == "Paused"
    assert "ps-badge-paused" in badge.classes  # the class the style sheet colours
    assert f".ps-badge-paused {{ background: {BADGES['paused']}" in CSS
    # Quasar's own colour class is `!important` in a cascade layer and would win over the theme.
    assert not any(c.startswith(("bg-", "text-")) for c in badge.classes)
    user.find(marker="stop").click()
    await settle()


async def test_recording_that_cannot_write_is_reported(env: Env) -> None:
    user = env.user
    await start_recording(env)
    session = env.recorder._session
    assert session is not None
    session.tracks[0].writer.close()
    session.tracks[0].writer = FullDiskWriter()

    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.recorder.pump()

    await until(lambda: user.notify.contains("cannot write the audio files"), deadline_s=10)
    await user.should_see("STOPPED")
    run_id = session.run_id
    user.find(marker="stop").click()
    await settle()
    await user.should_not_see("STOPPED")
    assert env.store.load_info(run_id).state is RecordingState.INTERRUPTED


async def test_running_recording_shows_no_stale_duration(env: Env) -> None:
    user = env.user
    await start_recording(env)
    env.clock.advance(5.0)
    await settle()

    await user.should_see("REC")
    await user.should_not_see("0:00 · Mic")  # the clock in the header is the live duration
    user.find(marker="stop").click()
    await settle()


async def test_record_needs_an_idle_recorder_and_a_selected_device(env: Env) -> None:
    user = env.user
    assert not is_enabled(user, "start")
    assert not is_enabled(user, "pause")
    assert not is_enabled(user, "stop")

    user.find(marker=device_marker(MIC.id)).click()
    await settle()
    assert is_enabled(user, "start")

    user.find(marker="start").click()
    await settle()
    assert not is_enabled(user, "start")
    assert is_enabled(user, "pause")
    assert is_enabled(user, "stop")

    user.find(marker="stop").click()
    await settle()
    assert is_enabled(user, "start")


async def test_a_recorder_error_is_notified_once_until_it_changes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    status = [RecorderStatus(state=RecorderState.IDLE)]
    monkeypatch.setattr(env.controller.recording, "status", lambda: status[0])

    assert user.client
    client = user.client

    async def tick_with(error: str | None) -> None:
        status[0] = RecorderStatus(state=RecorderState.IDLE, error=error)
        with client:
            await env.page.tick()

    def notified(error: str) -> int:
        return sum(error in message for message in user.notify.messages)

    await tick_with("Disk A is full")
    await tick_with("Disk A is full")
    await tick_with("Disk A is full")
    assert notified("Disk A is full") == 1

    await tick_with("Disk B is full")
    await tick_with("Disk B is full")
    assert (notified("Disk A is full"), notified("Disk B is full")) == (1, 1)

    await tick_with(None)
    await tick_with("Disk A is full")
    assert notified("Disk A is full") == 2


async def test_pressing_record_does_not_freeze_the_window_while_devices_open(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()

    await poll(env.backend.opening.is_set, deadline_s=5)  # the loop ran on while the open waits

    assert not button_of(env, "start").enabled
    assert not button_of(env, "stop").enabled
    release.set()
    await settle()
    assert env.controller.recording.status().state is RecorderState.RECORDING
    assert button_of(env, "stop").enabled
    env.user.find(marker="stop").click()
    await settle()


async def test_pressing_stop_twice_saves_once_without_an_error(env: Env) -> None:
    await start_recording(env)

    stop = env.user.find(marker="stop")
    stop.click()
    stop.click()
    await settle()

    assert env.controller.recording.status().state is RecorderState.IDLE
    assert not env.user.notify.contains("No recording")


async def test_the_level_meters_are_not_red_while_recording(env: Env) -> None:
    await start_recording(env)

    meter = env.user.find(marker="level-" + device_marker(MIC.id)).elements.pop()

    assert "negative" not in str(meter.props["color"])
    env.user.find(marker="stop").click()
    await settle()


async def test_presses_that_arrive_while_a_start_is_running_are_ignored(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle()
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()
    await poll(env.backend.opening.is_set, deadline_s=5)

    await env.page.controls.start()  # the second press of a double click
    await env.page.controls.pause_or_resume()
    await env.page.controls.stop()

    release.set()
    await settle()
    assert env.controller.recording.status().state is RecorderState.RECORDING
    assert not env.user.notify.contains("already")
    env.user.find(marker="stop").click()
    await settle()


async def test_a_speaker_that_plays_nothing_is_reported_once_per_silence(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    status = [RecorderStatus(state=RecorderState.IDLE)]
    monkeypatch.setattr(env.controller.recording, "status", lambda: status[0])
    assert env.user.client
    client = env.user.client

    async def tick_with(silent: frozenset[str]) -> None:
        status[0] = RecorderStatus(
            state=RecorderState.RECORDING,
            run_id="2026-11-26_09-30-00",
            devices=frozenset({SPEAKERS.id}),
            silent=silent,
        )
        with client:
            await env.page.tick()

    def reports() -> int:
        return sum("Nothing has played on Speakers B" in m for m in env.user.notify.messages)

    await tick_with(frozenset({SPEAKERS.id}))
    await tick_with(frozenset({SPEAKERS.id}))
    assert reports() == 1
    await tick_with(frozenset())
    await tick_with(frozenset({SPEAKERS.id}))

    assert reports() == 2


async def test_a_recording_that_paused_by_itself_says_why_once(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    notice = "The computer was asleep for 42 minutes, so the recording was paused."
    status = RecorderStatus(state=RecorderState.PAUSED, run_id="2026-11-26_09-30-00", notice=notice)
    monkeypatch.setattr(env.controller.recording, "status", lambda: status)
    assert env.user.client
    with env.user.client:
        await env.page.tick()
        await env.page.tick()

    assert sum(notice in m for m in env.user.notify.messages) == 1
