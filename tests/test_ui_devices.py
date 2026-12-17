from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing.user import User
from samples import MIC, SPEAKERS
from ui_checks import button_of
from ui_harness import (
    Env,
    echo_play,
    element_of,
    has_marker,
    hides,
    page_env,
    sees,
    settle,
    start_recording,
    until,
)

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice, RecorderState
from pyscribe.ui.control.devices import LOOK_FIRST_S
from pyscribe.ui.theme import CSS
from pyscribe.ui.view.describe import device_marker
from pyscribe.ui.view.devices import no_devices


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_shows_inputs_and_outputs(env: Env) -> None:
    await sees(env.user, "Microphones")
    await sees(env.user, "System audio")
    await sees(env.user, "Mic A")
    await sees(env.user, "Speakers B")
    await sees(env.user, "Nothing recorded yet")
    await sees(env.user, "Ready to record")


async def test_level_meters_move_without_recording(env: Env) -> None:
    def level() -> float:
        meter = env.user.find(marker="level-" + device_marker(MIC.id)).elements.pop()
        assert isinstance(meter, ui.linear_progress)
        return float(meter.value)

    await settle(env)
    assert level() == 0.0

    env.backend.emit(MIC.id, 0.02, at=env.clock.now(), value=0.3)

    await until(env, lambda: level() > 0.5)
    assert env.controller.recording.status().run_id is None


async def test_a_level_meter_is_green_for_a_ticked_device_and_grey_for_the_others(env: Env) -> None:
    def meters() -> list[tuple[object, bool]]:
        found = []
        for device in (MIC, SPEAKERS):
            meter = element_of(env.user, "level-" + device_marker(device.id), ui.linear_progress)
            found.append((meter.props.get("color"), "ps-level" in meter.classes))
        return found

    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)

    assert meters() == [(None, True), (None, True)]
    assert element_of(env.user, device_marker(MIC.id), ui.element).classes.count("selected") == 1
    assert ".ps-level { color: var(--ps-dim); }" in CSS
    assert ".ps-device.selected .ps-level { color: var(--ps-sound); }" in CSS


async def test_level_meters_keep_moving_once_the_devices_are_drawn_again(env: Env) -> None:
    env.user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)

    env.backend.emit(MIC.id, 0.02, at=env.clock.now(), value=0.3)

    meter = env.user.find(marker="level-" + device_marker(MIC.id)).elements.pop()
    assert isinstance(meter, ui.linear_progress)
    await until(env, lambda: float(meter.value) > 0.5)


async def test_device_can_be_added_while_recording(env: Env) -> None:
    user = env.user
    await start_recording(env)
    await sees(user, "Recording")

    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)

    assert env.controller.recording.status().devices == {MIC.id, SPEAKERS.id}
    user.find(marker="stop").click()
    await settle(env)


async def test_device_failure_is_reported(env: Env) -> None:
    env.backend.fail_open.add(MIC.id)
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)

    env.user.find(marker="start").click()
    await settle(env)

    await sees(env.user, "busy")
    assert env.controller.recording.status().run_id is None


async def test_device_that_fails_to_open_mid_recording_is_not_shown_as_recording(
    env: Env,
) -> None:
    user = env.user
    user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)
    user.find(marker="start").click()
    await settle(env)
    env.backend.fail_open.add(MIC.id)

    user.find(marker=device_marker(MIC.id)).click()
    await settle(env)

    await sees(user, "busy")
    assert env.controller.recording.status().devices == {SPEAKERS.id}
    assert MIC.id not in env.controller.devices.selected
    user.find(marker="stop").click()
    await settle(env)


async def test_disconnected_device_is_flagged(env: Env) -> None:
    user = env.user
    await start_recording(env)
    await sees(user, "Recording")

    env.backend.streams[MIC.id].active = False  # the recorder's stream died: headset unplugged

    # Only the page's periodic tick notices this, so wait for it rather than for a click's refresh.
    await until(env, lambda: user.notify.contains("Mic A disconnected"))
    await settle(env)
    await sees(user, "Disconnected")

    env.clock.advance(RECONNECT_EVERY_S)
    env.recorder.pump()
    env.backend.emit(MIC.id, 0.1, at=env.clock.now())
    env.recorder.pump()
    await until(env, lambda: user.notify.contains("Mic A is back"))
    await settle(env)
    await hides(user, "Disconnected")
    user.find(marker="stop").click()
    await settle(env)


async def test_missing_devices_are_said_to_be_missing(env: Env) -> None:
    env.backend.devices.clear()

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, "No devices found.")
    await hides(env.user, "Mic A")


async def test_a_device_that_cannot_be_metered_shows_why(env: Env) -> None:
    env.backend.fail_open.add(MIC.id)

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, "No level: Device Mic A is busy")


async def test_new_devices_wait_for_the_end_of_a_recording(env: Env) -> None:
    await start_recording(env)

    env.user.find(marker="refresh-devices").click()

    await until(env, lambda: env.user.notify.contains("Newly plugged devices"))
    assert env.controller.recording.status().run_id is not None
    env.user.find(marker="stop").click()
    await settle(env)


async def test_a_failing_device_search_is_reported(env: Env) -> None:
    env.backend.list_error = OSError("audio service down")

    env.user.find(marker="refresh-devices").click()

    await until(env, lambda: env.user.notify.contains("audio service down"))


def _check_icons(user: User, marker: str) -> list[str]:
    row = element_of(user, marker, ui.element)
    [box] = [e for e in row.descendants() if "ps-check" in e.classes]
    return [str(e.props["name"]) for e in box.descendants() if isinstance(e, ui.icon)]


async def test_a_selected_device_shows_a_checked_box(env: Env) -> None:
    user = env.user
    assert _check_icons(user, device_marker(MIC.id)) == []

    user.find(marker=device_marker(MIC.id)).click()
    await settle(env)

    assert _check_icons(user, device_marker(MIC.id)) == ["check"]
    assert _check_icons(user, device_marker(SPEAKERS.id)) == []


async def test_devices_that_cannot_be_listed_at_start_are_shown_in_the_window(env: Env) -> None:
    env.backend.list_error = OSError("sound server is down")
    with pytest.raises(OSError, match="sound server"):
        env.controller.devices.refresh()

    await env.user.open("/")

    assert env.user.notify.contains("The audio devices could not be listed: sound server is down")
    [problem] = env.user.find(marker="device-error").elements
    assert isinstance(problem, ui.label)
    assert problem.text == "The audio devices could not be listed: sound server is down"


async def test_a_device_problem_goes_when_the_devices_can_be_listed_again(env: Env) -> None:
    env.backend.list_error = OSError("sound server is down")
    env.user.find(marker="refresh-devices").click()
    await until(env, lambda: has_marker(env.user, "device-error"))
    env.backend.list_error = None

    env.user.find(marker="refresh-devices").click()

    await until(env, lambda: not has_marker(env.user, "device-error"))
    await sees(env.user, "Mic A")


async def test_the_last_recording_device_cannot_be_unticked(env: Env) -> None:
    user = env.user
    await start_recording(env)

    user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    await sees(user, "Stop recording \u201cMic A\u201d?")
    user.find(marker="confirm").click()
    await settle(env)

    await until(
        env,
        lambda: user.notify.contains(
            "A recording needs at least one device. Stop the recording instead."
        ),
    )
    assert env.controller.recording.status().devices == {MIC.id}
    assert _check_icons(user, device_marker(MIC.id)) == ["check"]
    user.find(marker="stop").click()
    await settle(env)


async def test_why_a_device_stays_lost_is_said_once(env: Env) -> None:
    user = env.user
    reason = "Example Mic now runs at 44100 Hz, not the 48000 Hz of its track."
    assert user.client
    client = user.client

    async def tick_with(reasons: dict[str, str]) -> None:
        env.recorder.reported = RecorderStatus(
            state=RecorderState.RECORDING,
            run_id="2026-11-26_09-30-00",
            devices=frozenset({MIC.id}),
            lost=frozenset({MIC.id}),
            lost_reasons=reasons,
        )
        with client:
            await env.page.tick()

    await tick_with({})
    await tick_with({MIC.id: reason})
    assert sum(reason in message for message in user.notify.messages) == 1
    await tick_with({MIC.id: reason})

    assert sum(reason in message for message in user.notify.messages) == 1


async def test_the_devices_list_keeps_a_device_the_recording_still_holds(env: Env) -> None:
    await start_recording(env)
    env.backend.devices.remove(MIC)

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, marker=device_marker(MIC.id))
    env.user.find(marker="stop").click()
    await settle(env)


async def test_a_mis_click_on_a_live_device_asks_before_it_leaves_the_recording(
    env: Env,
) -> None:
    await start_recording(env)
    env.user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)
    assert env.controller.recording.status().devices == {MIC.id, SPEAKERS.id}

    env.user.find(marker=device_marker(SPEAKERS.id)).click()
    await settle(env)
    await sees(env.user, "Stop recording \u201cSpeakers B\u201d?")
    assert env.controller.recording.status().devices == {MIC.id, SPEAKERS.id}
    assert button_of(env, "confirm").text == "Remove"
    env.user.find(marker="confirm").click()
    await settle(env)

    assert env.controller.recording.status().devices == {MIC.id}
    env.user.find(marker="stop").click()
    await settle(env)


async def test_a_selected_device_that_is_unplugged_is_named(env: Env) -> None:
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    env.backend.devices.remove(MIC)

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, "Selected but not connected: Mic A")
    assert not button_of(env, "start").enabled


async def _unplug_selected(env: Env, *devices: AudioDevice) -> None:
    for device in devices:
        if device.id not in env.controller.devices.selected:
            env.user.find(marker=device_marker(device.id)).click()
            await settle(env)
        env.backend.devices.remove(device)
    env.user.find(marker="refresh-devices").click()
    await until(env, lambda: not any(d in env.controller.devices.listed for d in devices))


async def test_a_selected_device_that_comes_back_shows_up_without_a_refresh(env: Env) -> None:
    await _unplug_selected(env, MIC)
    await sees(env.user, "Selected but not connected: Mic A")

    env.backend.devices.insert(0, MIC)  # plugged in again, or a KVM switch turned back
    env.clock.advance(LOOK_FIRST_S)
    await until(env, lambda: MIC in env.controller.devices.listed)

    await hides(env.user, "Selected but not connected")
    env.user.find(marker=device_marker(MIC.id))
    assert button_of(env, "start").enabled


async def test_the_missing_devices_hint_can_be_hidden_until_another_goes_missing(
    env: Env,
) -> None:
    await _unplug_selected(env, MIC)

    env.user.find(marker="hide-missing-devices").click()
    await settle(env)
    await hides(env.user, "Selected but not connected")

    await _unplug_selected(env, SPEAKERS)
    await sees(env.user, "Selected but not connected: Mic A, Speakers B")


async def test_no_devices_found_says_what_to_check(env: Env) -> None:
    env.backend.devices.clear()

    env.user.find(marker="refresh-devices").click()
    await settle(env)

    await sees(env.user, no_devices())


@pytest.mark.parametrize(
    ("platform", "says"),
    [
        ("darwin", "Microphone and System Audio Recording"),
        ("win32", "Settings, Privacy & security, Microphone"),
        ("linux", "connected."),
    ],
)
def test_the_hint_without_devices_names_only_this_system_s_settings(
    platform: str, says: str
) -> None:
    hint = no_devices(platform)

    assert says in hint
    assert ("macOS" not in hint, hint.count("Allow")) == (True, platform != "linux")
