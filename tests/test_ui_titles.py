"""The title of a recording: typing, saving, renaming, and what a refresh may redraw."""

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
    select_run,
    settle,
    transcribed_recording,
    until,
)

from pyscribe.domain.notes import TITLE_MAX, RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.ui.control.views import RunView
from pyscribe.ui.formatting import format_created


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
    await settle()

    assert env.store.load_notes(run_id).title == "Weekly sync"
    await user.should_see("Weekly sync")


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
    assert field.props["placeholder"] == format_created(plain.created)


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
    await settle()

    assert "Weekly sync" in label_texts(user)


async def _editing(env: Env, text: str) -> tuple[ui.input, RunInfo]:
    """Select a transcribed recording and type `text` into its title, without leaving the field."""
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(text)
    return field, info


async def test_a_title_being_typed_survives_the_refresh_a_job_change_causes(env: Env) -> None:
    user = env.user
    field, info = await _editing(env, "Weekly sy")
    env.controller.summaries.summarize(info.id)  # a summary arrives, and names the recording
    other = add_run(env, 2, status=done_status())  # a job changes: the next tick redraws the page

    await until(lambda: is_listed(user, other.id), deadline_s=10)
    await until(lambda: has_marker(user, f"summary:{info.id}"), deadline_s=10)

    assert element_of(user, f"title:{info.id}", ui.input) is field
    assert field.value == "Weekly sy"


async def test_a_focused_title_is_not_rebuilt_by_a_refresh(env: Env) -> None:
    info = add_run(env, 1)
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.user.find(marker=f"title:{info.id}").trigger("focus")

    await env.page.listing.refresh()
    await settle()

    assert element_of(env.user, f"title:{info.id}", ui.input) is field


async def test_a_title_that_is_not_being_edited_follows_the_saved_one(env: Env) -> None:
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    field = element_of(env.user, f"title:{info.id}", ui.input)
    env.controller.summaries.summarize(info.id)  # the summary names the untitled recording

    await env.page.listing.refresh()
    await settle()

    renamed = element_of(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Plan für Q1"


async def test_leaving_the_title_field_unchanged_saves_and_redraws_nothing(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = add_run(env, 1, notes=RunNotes(title="Budget review"))
    await select_run(env, info.id)
    saved: list[str] = []
    monkeypatch.setattr(env.controller.actions, "set_title", lambda _id, title: saved.append(title))
    field = element_of(env.user, f"title:{info.id}", ui.input)
    row = element_of(env.user, f"run:{info.id}", ui.element)

    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    await settle()

    assert saved == []
    assert element_of(env.user, f"title:{info.id}", ui.input) is field
    assert element_of(env.user, f"run:{info.id}", ui.element) is row


async def test_a_changed_title_is_saved_once_however_often_the_field_is_left(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    field, info = await _editing(env, "Weekly sync")
    saved: list[str] = []
    set_title = env.controller.actions.set_title

    def record(run_id: str, title: str) -> None:
        saved.append(title)
        set_title(run_id, title)

    monkeypatch.setattr(env.controller.actions, "set_title", record)

    env.user.find(marker=f"title:{info.id}").trigger("blur").trigger("blur")
    await settle()

    assert saved == ["Weekly sync"]
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert field.value == "Weekly sync"


async def test_blanks_around_the_saved_title_are_no_change(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    info = add_run(env, 1, notes=RunNotes(title="Budget review"))
    await select_run(env, info.id)
    saved: list[str] = []
    monkeypatch.setattr(env.controller.actions, "set_title", lambda _id, title: saved.append(title))
    field = element_of(env.user, f"title:{info.id}", ui.input)

    env.user.find(marker=f"title:{info.id}").trigger("focus").type("   ").trigger("blur")
    await settle()

    assert saved == []
    assert field.value == "Budget review"  # shown as saved


async def test_a_title_that_cannot_be_saved_is_explained_and_the_saved_one_is_shown(
    env: Env,
) -> None:
    field, info = await _editing(env, "x" * 201)

    env.user.find(marker=f"title:{info.id}").trigger("blur")
    await settle()

    assert env.user.notify.contains("at most 200 characters")
    assert field.value == ""
    assert env.store.load_notes(info.id).title is None


async def test_what_is_typed_in_the_title_is_saved_before_another_recording_is_shown(
    env: Env,
) -> None:
    field, info = await _editing(env, "Weekly sync")
    other = add_run(env, 2)
    await env.page.listing.refresh()
    await settle()

    env.page.selection.select(other.id)  # e.g. an import finishing while the title is being typed
    await settle()

    assert field.value == "Weekly sync"
    assert env.store.load_notes(info.id).title == "Weekly sync"
    assert has_marker(env.user, f"title:{other.id}")


async def test_a_title_typed_for_an_unreadable_recording_is_not_saved_onto_it_later(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    field, info = await titled_and_shown(env)
    other = add_run(env, 2)
    env.user.find(marker=f"title:{info.id}").trigger("focus").type(" and more")
    run = env.controller.runs.view

    def unreadable(_run_id: str | None) -> RunView:
        msg = "folder unreadable"
        raise OSError(msg)

    monkeypatch.setattr(env.controller.runs, "view", unreadable)
    await env.page.listing.refresh()
    await settle()
    monkeypatch.setattr(env.controller.runs, "view", run)

    await env.page.listing.refresh()
    env.user.find(marker=f"run:{other.id}").click()
    await settle()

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
    await settle()

    assert env.store.load_notes(run_id).title is None
    [field] = title.elements
    assert isinstance(field, ui.input)
    assert field.value == ""
