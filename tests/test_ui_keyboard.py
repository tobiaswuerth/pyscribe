from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fake_services import Hold
from fakes import FakeHub
from hang_guards import poll
from nicegui import ui
from samples import MIC, NOW
from ui_checks import button_of, choose_remote, old_runs
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    long_transcript,
    page_env,
    sees,
    select_run,
    settle,
    start_recording,
    transcribed_recording,
)

from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.ui.view.describe import device_marker


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


@pytest.fixture
async def env_without_token(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play, FakeHub(token=None)):
        yield e


async def test_recordings_and_devices_are_focusable_controls_with_a_role(env: Env) -> None:
    info = add_run(env, 1)
    await select_run(env, info.id)
    run_row = element_of(env.user, f"run:{info.id}", ui.element)
    mic_row = element_of(env.user, device_marker(MIC.id), ui.element)

    assert (run_row.props["role"], str(run_row.props["tabindex"])) == ("option", "0")
    assert (mic_row.props["role"], str(mic_row.props["tabindex"])) == ("checkbox", "0")
    assert mic_row.props["aria-checked"] == "false"
    env.user.find(marker=device_marker(MIC.id)).click()
    await settle(env)
    assert element_of(env.user, device_marker(MIC.id), ui.element).props["aria-checked"] == "true"


@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_a_recording_is_selected_with_the_keyboard(env: Env, key: str) -> None:
    older, newer = old_runs(env, 2)
    await env.user.open("/")
    assert has_marker(env.user, f"title:{newer}")

    env.user.find(marker=f"run:{older}").trigger(key)
    await settle(env)

    assert has_marker(env.user, f"title:{older}")
    assert "selected" in element_of(env.user, f"run:{older}", ui.element).classes


@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_a_device_is_ticked_with_the_keyboard_and_keeps_the_focus(
    env: Env, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    focused: list[ui.element] = []

    def record(self: ui.element, name: str, *args: object, **kwargs: object) -> None:
        del args, kwargs
        if name == "focus":
            focused.append(self)

    monkeypatch.setattr(ui.element, "run_method", record)
    hold = Hold()
    env.store.switches.after_listing = hold.block

    env.user.find(marker=device_marker(MIC.id)).trigger(key)
    await poll(hold.started.is_set)
    hold.release.set()
    await settle(env)

    assert env.controller.devices.selected == {MIC.id}
    assert focused == [element_of(env.user, device_marker(MIC.id), ui.element)]


async def test_a_device_that_is_gone_is_explained_without_moving_the_focus(env: Env) -> None:
    await env.page.devices.toggle("input:Unplugged")

    assert env.user.notify.contains("no longer available")


async def test_every_icon_only_control_and_every_field_has_a_name(
    env_without_token: Env,
) -> None:
    env = env_without_token
    summary = Summary(markdown="## Summary\n\nText", model="haiku", created=NOW)
    info = add_run(env, 1, transcript=long_transcript(), notes=RunNotes(summary=summary))
    await select_run(env, info.id)
    detail_buttons = [b for b in env.user.find(kind=ui.button).elements if not b.text]
    detail_fields = env.user.find(kind=ui.input).elements
    await choose_remote(env)
    buttons = [*detail_buttons, *(b for b in env.user.find(kind=ui.button).elements if not b.text)]
    fields = [*detail_fields, *env.user.find(kind=ui.input).elements]

    assert len(buttons) >= 8
    assert [b.props["icon"] for b in buttons if not b.props.get("aria-label")] == []
    assert len(fields) >= 5
    unnamed = [f for f in fields if not (f.props.get("label") or f.props.get("aria-label"))]
    assert unnamed == []


async def test_themed_buttons_carry_no_quasar_colour_that_would_override_the_theme(
    env: Env,
) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"more:{run_id}").click()
    for marker, kind, colour in (
        (f"delete:{run_id}", ui.menu_item, "ps-error"),
        (f"delete-audio:{run_id}", ui.button, "ps-destroy"),
    ):
        button = element_of(env.user, marker, kind)
        assert colour in button.classes
        assert not any(c.startswith(("bg-", "text-")) for c in button.classes), marker


async def test_the_buttons_keep_their_elements_so_keyboard_focus_survives(env: Env) -> None:
    await sees(env.user, marker="start")
    stop_before = button_of(env, "stop").id

    await start_recording(env)

    assert button_of(env, "stop").id == stop_before
    env.user.find(marker="stop").click()
    await settle(env)


def _all_buttons(env: Env) -> list[ui.button]:
    return [e for e in env.page.w.feedback.client.elements.values() if isinstance(e, ui.button)]


async def test_every_button_text_is_written_as_typed_not_in_capitals(env: Env) -> None:
    env.user.find(marker="settings").click()
    await settle(env)
    env.controller.transcription.set_remote("http://worker.example.com:41738", "")
    _ = env.page.settings.content.refresh()
    await settle(env)

    buttons = _all_buttons(env)

    assert len(buttons) > 8
    for button in buttons:
        if button.text:
            assert "no-caps" in button.props, button.text


async def test_the_confirmation_can_be_answered_from_the_keyboard(env: Env) -> None:
    assert "autofocus" in button_of(env, "confirm").props
