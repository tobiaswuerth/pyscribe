from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_checks import titled_and_shown
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    has_marker,
    is_listed,
    label_texts,
    long_transcript,
    page_env,
    sees,
    select_run,
    settle,
    transcribed_recording,
    until,
)

from pyscribe.domain.notes import TITLE_MAX, RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.ui.control.state import MOVING
from pyscribe.ui.view.describe import short_date


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_an_entry_can_be_renamed(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)

    title = user.find(marker=f"title:{run_id}")
    title.type("Weekly sync")
    title.trigger("blur")
    await settle(env)

    assert env.store.load_notes(run_id).title == "Weekly sync"
    await sees(user, "Weekly sync")


async def test_the_title_field_holds_the_title_of_a_titled_recording(env: Env) -> None:
    user = env.user
    titled = add_run(env, 1, notes=RunNotes(title="Budget review"))
    plain = add_run(env, 2)

    await select_run(env, titled.id)
    field = element_of(user, f"title:{titled.id}", ui.input)
    assert field.value == "Budget review"

    await select_run(env, plain.id)
    field = element_of(user, f"title:{plain.id}", ui.input)
    assert field.value == ""
    assert field.props["placeholder"] == short_date(plain.created, year=env.controller.now().year)


async def test_enter_in_the_title_field_leaves_it_so_the_title_is_saved(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    user = env.user
    info = add_run(env, 1)
    await select_run(env, info.id)
    calls: list[tuple[ui.element, str]] = []

    def record(self: ui.element, name: str, *args: object, **kwargs: object) -> None:
        del args, kwargs
        calls.append((self, name))

    monkeypatch.setattr(ui.input, "run_method", record)
    field = element_of(user, f"title:{info.id}", ui.input)

    user.find(marker=f"title:{info.id}").trigger("keydown.enter")

    assert calls == [(field, "blur")]


async def test_renaming_shows_the_title_in_the_list_at_once(env: Env) -> None:
    user = env.user
    info = add_run(env, 1)
    await select_run(env, info.id)

    title = user.find(marker=f"title:{info.id}")
    title.type("Weekly sync")
    title.trigger("blur")
    await settle(env)

    assert "Weekly sync" in label_texts(user)


async def _editing(env: Env, text: str) -> tuple[ui.input, RunInfo]:
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(text)
    return field, info


async def test_a_title_being_typed_survives_the_refresh_a_job_change_causes(env: Env) -> None:
    user = env.user
    field, info = await _editing(env, "Weekly sy")
    env.controller.summaries.summarize(info.id)
    other = add_run(env, 2, status=done_status())

    await until(env, lambda: is_listed(user, other.id))
    await until(env, lambda: has_marker(user, f"summary:{info.id}"))

    assert element_of(user, f"title:{info.id}", ui.input) is field
    assert field.value == "Weekly sy"


async def test_a_focused_title_is_not_rebuilt_by_a_refresh(env: Env) -> None:
    info = add_run(env, 1)
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus")

    await env.page.listing.refresh()
    await settle(env)

    assert element_of(env.user, f"title:{info.id}", ui.input) is field


async def test_a_title_that_is_not_being_edited_follows_the_saved_one(env: Env) -> None:
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.controller.summaries.summarize(info.id)

    await env.page.listing.refresh()
    await settle(env)

    renamed = element_of(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Plan für Q1"


async def test_leaving_the_title_field_unchanged_saves_and_redraws_nothing(env: Env) -> None:
    info = add_run(env, 1, notes=RunNotes(title="Budget review"))
    await select_run(env, info.id)
    saved = env.store.switches.notes_saved
    saved.clear()
    field = element_of(env.user, f"title:{info.id}", ui.input)
    row = element_of(env.user, f"run:{info.id}", ui.element)

    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    await settle(env)

    assert saved == []
    assert element_of(env.user, f"title:{info.id}", ui.input) is field
    assert element_of(env.user, f"run:{info.id}", ui.element) is row


async def test_a_changed_title_is_saved_once_however_often_the_field_is_left(env: Env) -> None:
    field, info = await _editing(env, "Weekly sync")
    saved = env.store.switches.notes_saved
    saved.clear()

    env.user.find(marker=f"title:{info.id}").trigger("blur").trigger("blur")
    await settle(env)

    assert [notes.title for notes in saved] == ["Weekly sync"]
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert field.value == "Weekly sync"


async def test_blanks_around_the_saved_title_are_no_change(env: Env) -> None:
    info = add_run(env, 1, notes=RunNotes(title="Budget review"))
    await select_run(env, info.id)
    saved = env.store.switches.notes_saved
    saved.clear()
    field = element_of(env.user, f"title:{info.id}", ui.input)

    env.user.find(marker=f"title:{info.id}").trigger("focus").type("   ").trigger("blur")
    await settle(env)

    assert saved == []
    assert field.value == "Budget review"


async def test_a_title_that_cannot_be_saved_is_explained_and_stays_typed(
    env: Env,
) -> None:
    field, info = await _editing(env, "x" * 201)

    env.user.find(marker=f"title:{info.id}").trigger("blur")
    await settle(env)

    await until(env, lambda: env.user.notify.contains("at most 200 characters"))
    assert field.value == "x" * 201
    assert env.store.load_notes(info.id).title is None


async def test_a_title_that_could_not_be_saved_stays_typed_for_another_try(env: Env) -> None:
    field, info = await _editing(env, "Weekly sync")

    with env.controller.guard.moving():
        env.user.find(marker=f"title:{info.id}").trigger("blur")
        await settle(env)
        await until(env, lambda: env.user.notify.contains(MOVING))
    assert field.value == "Weekly sync"
    assert env.store.load_notes(info.id).title is None

    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    await settle(env)

    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert field.value == "Weekly sync"


async def test_escape_drops_a_title_that_could_not_be_saved(env: Env) -> None:
    field, info = await _editing(env, "Weekly sync")
    with env.controller.guard.moving():
        env.user.find(marker=f"title:{info.id}").trigger("blur")
        await settle(env)

    env.user.find(marker=f"title:{info.id}").trigger("keydown.escape")
    await settle(env)

    assert field.value == ""
    assert env.store.load_notes(info.id).title is None


async def test_what_is_typed_in_the_title_is_saved_before_another_recording_is_shown(
    env: Env,
) -> None:
    field, info = await _editing(env, "Weekly sync")
    other = add_run(env, 2)
    await env.page.listing.refresh()
    await settle(env)

    env.page.selection.select(other.id)  # e.g. an import finishing while the title is being typed
    await settle(env)

    assert field.value == "Weekly sync"
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert has_marker(env.user, f"title:{other.id}")


async def test_a_title_typed_for_an_unreadable_recording_is_not_saved_onto_it_later(
    env: Env,
) -> None:
    field, info = await titled_and_shown(env)
    other = add_run(env, 2)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(" and more")
    env.store.switches.entry_error = OSError("folder unreadable")
    await env.page.listing.refresh()
    await settle(env)
    env.store.switches.entry_error = None

    await env.page.listing.refresh()
    env.user.find(marker=f"run:{other.id}").click()
    await settle(env)

    assert field.value != ""
    assert env.store.load_notes(info.id).title == "Budget review"


async def test_a_title_cannot_be_typed_beyond_the_limit(env: Env) -> None:
    run_id = await transcribed_recording(env)

    field = env.user.find(marker=f"title:{run_id}").elements.pop()

    assert int(field.props["maxlength"]) == TITLE_MAX


async def test_escape_in_the_title_drops_what_was_typed(env: Env) -> None:
    run_id = await transcribed_recording(env)
    title = env.user.find(marker=f"title:{run_id}")

    title.type("Typo")
    title.trigger("keydown.escape")
    await settle(env)

    assert env.store.load_notes(run_id).title is None
    [field] = title.elements
    assert isinstance(field, ui.input)
    assert field.value == ""
