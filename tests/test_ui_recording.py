import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from hang_guards import poll
from nicegui import ui
from samples import MIC, SPEAKERS
from ui_checks import button_of
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    hides,
    is_enabled,
    labels_in,
    page_env,
    sees,
    settle,
    start_recording,
    until,
)

from pyscribe.audio.recorder import DISK_STUCK, RecorderStatus
from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState
from pyscribe.ui.theme import CSS
from pyscribe.ui.view.describe import device_marker


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_record_stop_transcribe_and_copy(env: Env) -> None:
    user = env.user
    user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)
    assert env.controller.devices.selected == {MIC.id, SPEAKERS.id}

    user.find(marker="start").click()
    await settle(env)
    await sees(user, "Recording")
    run_id = env.controller.recording.status().run_id
    assert run_id is not None
    env.clock.advance(3.0)
    env.backend.emit(MIC.id, 3.0, at=env.clock.now())

    user.find(marker="stop").click()
    await settle(env)
    await until(
        env, lambda: (s := env.jobs.watch.status(run_id)) is not None and s.state is JobState.DONE
    )
    await sees(user, marker=f"transcript-menu:{run_id}")
    info = env.store.load_info(run_id)
    assert [t.label for t in info.tracks] == ["Mic", "System"]

    await sees(user, marker=f"copy:{run_id}")
    user.find(marker=f"copy:{run_id}").click()
    await settle(env)
    assert len(env.clipboard.texts) == 1
    assert "] Speaker 1: Hallo aus" in env.clipboard.texts[0]
    assert "] Speaker 2: Hallo aus" in env.clipboard.texts[0]
    assert user.notify.contains("copied")


async def test_pause_and_resume(env: Env) -> None:
    user = env.user
    await start_recording(env)
    await sees(user, "Recording")

    user.find(marker="pause").click()
    await settle(env)
    await sees(user, "Paused")
    await sees(user, "Resume")
    user.find(marker="pause").click()
    await settle(env)
    await sees(user, "Pause")
    user.find(marker="stop").click()
    await settle(env)
    await hides(user, "Paused")


async def test_the_record_step_counts_the_time_of_the_recording(env: Env) -> None:
    await start_recording(env)
    await until(env, lambda: labels_in(env.user, "step:record") == ["Recording", "0:00"])

    for _ in range(30):
        env.clock.advance(0.1)
        env.backend.emit(MIC.id, 0.1, at=env.clock.now())
        env.recorder.pump()

    await until(env, lambda: labels_in(env.user, "step:record") == ["Recording", "0:03"])
    env.user.find(marker="pause").click()
    await settle(env)
    env.clock.advance(2.0)
    env.recorder.pump()
    await until(env, lambda: labels_in(env.user, "step:record") == ["Paused", "0:03"])


async def test_recording_that_cannot_write_is_reported(env: Env) -> None:
    user = env.user
    run_id = await start_recording(env)
    env.disk.files[0].fill()

    env.clock.advance(1.0)
    env.backend.emit(MIC.id, 1.0, at=env.clock.now())
    env.recorder.pump()

    await until(env, lambda: user.notify.contains("cannot write the audio files"))
    await sees(user, "Stopped")
    assert "still" in element_of(user, "rec-dot", ui.element).classes
    assert "ps-error" in element_of(user, "rec-word", ui.label).classes
    assert not is_enabled(user, "pause")
    user.find(marker="stop").click()
    await settle(env)
    await hides(user, "Stopped")
    assert env.store.load_info(run_id).state is RecordingState.INTERRUPTED


async def test_the_list_shows_the_clock_of_the_recording(env: Env) -> None:
    run_id = await start_recording(env)

    env.clock.advance(65.0)

    await until(env, lambda: element_of(env.user, f"status:{run_id}", ui.label).text == "1:05")
    env.user.find(marker="stop").click()
    await settle(env)


async def test_running_recording_shows_no_stale_duration(env: Env) -> None:
    user = env.user
    run_id = await start_recording(env)
    env.clock.advance(5.0)
    await settle(env)

    await sees(user, "Recording")
    assert not has_marker(user, f"counts:{run_id}")
    entry = element_of(user, f"run:{run_id}", ui.element)
    texts = [e.text for e in entry.descendants() if isinstance(e, ui.label) and e.text]
    assert "·" not in texts
    user.find(marker="stop").click()
    await settle(env)


async def test_record_needs_an_idle_recorder_and_a_selected_device(env: Env) -> None:
    user = env.user
    assert not is_enabled(user, "start")
    assert not is_enabled(user, "pause")
    assert not is_enabled(user, "stop")

    user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    assert is_enabled(user, "start")

    user.find(marker="start").click()
    await settle(env)
    assert not is_enabled(user, "start")
    assert is_enabled(user, "pause")
    assert is_enabled(user, "stop")

    user.find(marker="stop").click()
    await settle(env)
    assert is_enabled(user, "start")


async def test_a_recorder_error_is_notified_once_until_it_changes(env: Env) -> None:
    user = env.user

    assert user.client
    client = user.client

    async def tick_with(error: str | None) -> None:
        env.recorder.reported = RecorderStatus(state=RecorderState.IDLE, error=error)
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
    await settle(env)
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()

    await poll(env.backend.opening.is_set)

    assert not button_of(env, "start").enabled
    assert not button_of(env, "stop").enabled
    release.set()
    await settle(env)
    assert env.controller.recording.status().state is RecorderState.RECORDING
    assert button_of(env, "stop").enabled
    env.user.find(marker="stop").click()
    await settle(env)


async def test_pressing_stop_twice_saves_once_without_an_error(env: Env) -> None:
    await start_recording(env)

    stop = env.user.find(marker="stop")
    stop.click()
    stop.click()
    await settle(env)

    assert env.controller.recording.status().state is RecorderState.IDLE
    assert not env.user.notify.contains("No recording")


async def test_a_device_being_recorded_turns_red_with_its_level_until_the_recording_stops(
    env: Env,
) -> None:
    await start_recording(env)

    row = element_of(env.user, device_marker(MIC.id), ui.element)
    meter = element_of(env.user, "level-" + device_marker(MIC.id), ui.linear_progress)
    recording = ("recording" in row.classes, "color" in meter.props)
    env.user.find(marker="stop").click()
    await settle(env)

    assert recording == (True, False)
    assert "recording" not in element_of(env.user, device_marker(MIC.id), ui.element).classes
    assert ".ps-device.selected.recording { background: var(--ps-recbg); }" in CSS
    assert ".ps-device.selected.recording .ps-level { color: var(--ps-error); }" in CSS
    assert ".ps-device.selected.recording .ps-check { background: var(--ps-destroy); }" in CSS


async def test_presses_that_arrive_while_a_start_is_running_are_ignored(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    release = threading.Event()
    env.backend.slow_open = release
    env.user.find(marker="start").click()
    await poll(env.backend.opening.is_set)

    await env.page.controls.start()  # the second press of a double click
    await env.page.controls.pause_or_resume()
    await env.page.controls.stop()

    release.set()
    await settle(env)
    assert env.controller.recording.status().state is RecorderState.RECORDING
    assert not env.user.notify.contains("already")
    env.user.find(marker="stop").click()
    await settle(env)


async def test_a_speaker_that_plays_nothing_is_reported_once_per_silence(env: Env) -> None:
    assert env.user.client
    client = env.user.client

    async def tick_with(silent: frozenset[str]) -> None:
        env.recorder.reported = RecorderStatus(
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


async def test_a_recorder_notice_shows_until_its_cause_is_gone(env: Env) -> None:
    run_id = "2026-11-26_09-30-00"
    assert not has_marker(env.user, "recorder-notice")
    assert env.user.client
    env.recorder.reported = RecorderStatus(
        state=RecorderState.RECORDING, run_id=run_id, notice=DISK_STUCK
    )
    with env.user.client:
        await env.page.tick()
        await env.page.tick()
    await sees(env.user, DISK_STUCK)
    assert not any(DISK_STUCK in m for m in env.user.notify.messages)

    env.recorder.reported = RecorderStatus(state=RecorderState.RECORDING, run_id=run_id)
    with env.user.client:
        await env.page.tick()
    await hides(env.user, DISK_STUCK)
    assert not has_marker(env.user, "recorder-notice")


async def test_pause_and_stop_show_only_while_a_recording_runs(env: Env) -> None:
    user = env.user
    await sees(user, marker="start")
    await hides(user, marker="pause")
    await hides(user, marker="stop")

    run_id = await start_recording(env)
    await hides(user, marker="start")
    assert not has_marker(user, f"player:{run_id}")
    await sees(user, marker="pause")
    await sees(user, marker="stop")
    assert "still" not in element_of(user, "rec-dot", ui.element).classes

    user.find(marker="pause").click()
    await settle(env)
    assert "still" in element_of(user, "rec-dot", ui.element).classes
    user.find(marker="stop").click()
    await settle(env)
    await sees(user, marker="start")
    await hides(user, marker="pause")
    await hides(user, marker="stop")
    await hides(user, marker="rec-dot")
