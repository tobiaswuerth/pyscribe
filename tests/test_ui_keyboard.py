import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fake_services import Hold
from fakes import FakeHub
from hang_guards import poll
from nicegui import ui
from nicegui.testing.user import User
from samples import MIC, NOW
from ui_bulk_checks import select_all
from ui_checks import button_of, choose_remote, old_runs
from ui_harness import (
    Env,
    add_run,
    done_status,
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


def _focus_calls(monkeypatch: pytest.MonkeyPatch) -> list[ui.element]:
    focused: list[ui.element] = []

    def record(self: ui.element, name: str, *args: object, **kwargs: object) -> None:
        del args, kwargs
        if name == "focus":
            focused.append(self)

    monkeypatch.setattr(ui.element, "run_method", record)
    return focused


@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_a_device_is_ticked_with_the_keyboard_and_keeps_the_focus(
    env: Env, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    focused = _focus_calls(monkeypatch)
    hold = Hold()
    env.store.switches.after_listing = hold.block

    env.user.find(marker=device_marker(MIC.id)).trigger(key)
    await poll(hold.started.is_set)
    hold.release.set()
    await settle(env)

    assert env.controller.devices.selected == {MIC.id}
    assert focused == [element_of(env.user, device_marker(MIC.id), ui.element)]


def test_what_is_pressed_gets_its_role_with_its_keys_in_one_place() -> None:
    # Set by hand, a role comes without the keys it promises: a "button" that ignored Space.
    view = Path(__file__).parents[1] / "src" / "pyscribe" / "ui" / "view"
    pressed = re.compile(r"role=(?:button|checkbox|menuitem|option|radio|switch|tab)\b")

    by_hand = {
        path.name for path in view.glob("*.py") if pressed.search(path.read_text(encoding="utf-8"))
    }

    assert by_hand == set()


async def test_a_device_that_is_gone_is_explained_without_moving_the_focus(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    focused = _focus_calls(monkeypatch)

    await env.page.devices.toggle("input:Unplugged")

    assert env.user.notify.contains("no longer available")
    assert focused == []


async def test_every_icon_only_control_and_every_field_has_a_name(
    env_without_token: Env,
) -> None:
    env = env_without_token
    summary = Summary(markdown="## Summary\n\nText", model="haiku", created=NOW)
    info = add_run(env, 1, transcript=long_transcript(), notes=RunNotes(summary=summary))
    await select_run(env, info.id)
    detail_buttons = [b for b in env.user.find(kind=ui.button).elements if not b.text]
    detail_fields = _fields(env.user)
    await choose_remote(env)
    buttons = [*detail_buttons, *(b for b in env.user.find(kind=ui.button).elements if not b.text)]
    fields = [*detail_fields, *_fields(env.user)]

    assert len(buttons) >= 8
    assert [b.props["icon"] for b in buttons if not b.props.get("aria-label")] == []
    assert {type(field) for field in fields} == {ui.input, ui.select, ui.switch}
    unnamed = [f for f in fields if not (f.props.get("label") or f.props.get("aria-label"))]
    assert unnamed == []


def _fields(user: User) -> list[ui.element]:
    assert user.client
    kinds = (ui.input, ui.textarea, ui.select, ui.switch, ui.checkbox)
    return [e for e in user.client.elements.values() if isinstance(e, kinds)]


def _openers(env: Env, marker: str) -> list[ui.element]:
    menus = [e for e in env.page.w.feedback.client.elements.values() if isinstance(e, ui.menu)]
    openers = [menu.parent_slot.parent for menu in menus if menu.parent_slot is not None]
    assert element_of(env.user, marker, ui.element) in openers
    return openers


async def test_what_opens_a_menu_says_so_to_a_screen_reader(env: Env) -> None:
    done = add_run(
        env,
        1,
        transcript=long_transcript(),
        status=done_status(),
        notes=RunNotes(summary=Summary(markdown="Kurz.", model="haiku", created=NOW)),
    )
    plain = add_run(env, 2)

    await select_run(env, done.id)
    openers = _openers(env, f"summary-menu:{done.id}")
    await select_run(env, plain.id)
    openers += _openers(env, f"transcribe-menu:{plain.id}")
    await select_all(env, [done.id, plain.id])
    openers += _openers(env, "bulk-save-notes")

    assert [o for o in openers if o.props.get("aria-haspopup") != "menu"] == []


async def test_themed_buttons_carry_no_quasar_colour_that_would_override_the_theme(
    env: Env,
) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"more:{run_id}").click()
    for marker, kind, colour in (
        (f"delete:{run_id}", ui.menu_item, "ps-error"),
        (f"delete-audio:{run_id}", ui.button, "ps-remove"),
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
