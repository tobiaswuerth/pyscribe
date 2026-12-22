from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fakes import make_old
from nicegui import core, ui
from samples import NOW
from ui_harness import (
    Env,
    add_run,
    echo_play,
    element_of,
    has_marker,
    page_env,
    select_run,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.notes import USER_NOTES_MAX, RunNotes, Summary


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_notes_written_while_recording_are_kept_with_the_recording(env: Env) -> None:
    run_id = await start_recording(env)
    assert has_marker(env.user, "tab-notes")

    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type("Anna: the budget is 40k")
    field.trigger("blur")
    await settle(env)

    assert env.store.load_notes(run_id).user_notes == "Anna: the budget is 40k"
    env.user.find(marker="stop").click()
    await settle(env)


async def test_notes_shown_again_hold_what_was_written(env: Env) -> None:
    run_id = add_run(env, 1).id
    env.controller.actions.set_user_notes(run_id, "Agenda: budget, hiring")

    await select_run(env, run_id)
    env.user.find(marker="tab-notes").click()
    await settle(env)

    assert element_of(env.user, f"user-notes:{run_id}", ui.textarea).value == (
        "Agenda: budget, hiring"
    )


async def test_notes_being_typed_survive_a_change_of_the_recording(env: Env) -> None:
    run_id = add_run(env, 1).id
    await select_run(env, run_id)
    env.user.find(marker="tab-notes").click()
    await settle(env)
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.trigger("focus")
    field.type("Half a thought")

    env.controller.actions.set_title(run_id, "Weekly sync")  # redraws the recording
    await until(env, lambda: has_marker(env.user, f"user-notes:{run_id}"))
    await settle(env)

    assert element_of(env.user, f"user-notes:{run_id}", ui.textarea).value == "Half a thought"


async def test_leaving_a_recording_keeps_its_notes(env: Env) -> None:
    first, second = add_run(env, 1).id, add_run(env, 2).id
    await select_run(env, first)
    env.user.find(marker="tab-notes").click()
    await settle(env)
    env.user.find(marker=f"user-notes:{first}").type("Follow up with Anna")

    await select_run(env, second)

    assert env.store.load_notes(first).user_notes == "Follow up with Anna"


async def test_notes_too_long_are_refused_with_what_to_do(env: Env) -> None:
    run_id = add_run(env, 1).id
    await select_run(env, run_id)
    env.user.find(marker="tab-notes").click()
    await settle(env)

    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type("x" * (USER_NOTES_MAX + 1))
    field.trigger("blur")
    await settle(env)

    assert env.user.notify.contains("at most 200,000 characters")
    assert env.store.load_notes(run_id).user_notes == ""


async def test_the_notes_field_fills_the_page_below_the_recording(env: Env) -> None:
    run_id = add_run(env, 1).id

    await select_run(env, run_id)
    env.user.find(marker="tab-notes").click()
    await settle(env)

    field = element_of(env.user, f"user-notes:{run_id}", ui.textarea)
    assert "ps-user-notes" in field.classes
    assert "autogrow" not in field.props
    assert "min-h-full" in element_of(env.user, "run-page", ui.column).classes


async def _notes_tab(env: Env, run_id: str) -> None:
    await select_run(env, run_id)
    env.user.find(marker="tab-notes").click()
    await settle(env)


def _field_value(env: Env, run_id: str) -> str:
    return str(element_of(env.user, f"user-notes:{run_id}", ui.textarea).value)


async def test_a_field_only_focused_is_not_drawn_anew(env: Env) -> None:
    run_id = add_run(env, 1).id
    await _notes_tab(env, run_id)
    field = element_of(env.user, f"user-notes:{run_id}", ui.textarea)
    env.user.find(marker=f"user-notes:{run_id}").trigger("focus")

    env.controller.actions.set_title(run_id, "Weekly sync")
    await settle(env)

    assert element_of(env.user, f"user-notes:{run_id}", ui.textarea) is field


async def test_notes_refused_stay_in_the_field_to_be_shortened(env: Env) -> None:
    run_id = add_run(env, 1).id
    await _notes_tab(env, run_id)
    too_long = "x" * (USER_NOTES_MAX + 1)
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type(too_long)
    field.trigger("blur")
    await settle(env)

    env.controller.actions.set_title(run_id, "Weekly sync")
    await settle(env)

    assert _field_value(env, run_id) == too_long


@pytest.mark.parametrize("typed", ["Agenda", "Agenda\n", "  Agenda  "])
async def test_notes_saved_are_drawn_anew_when_they_change_elsewhere(env: Env, typed: str) -> None:
    run_id = add_run(env, 1).id
    await _notes_tab(env, run_id)
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type(typed)
    field.trigger("blur")
    await settle(env)
    assert _field_value(env, run_id) == "Agenda"

    env.controller.actions.set_user_notes(run_id, "Agenda, as another window wrote it")

    await until(env, lambda: _field_value(env, run_id) == "Agenda, as another window wrote it")


async def test_leaving_notes_unchanged_writes_nothing(env: Env) -> None:
    run_id = add_run(env, 1).id
    env.controller.actions.set_user_notes(run_id, "Agenda")
    notes = env.store.folders.run_dir(run_id) / "notes.json"
    make_old(notes)
    before = notes.stat().st_mtime
    await _notes_tab(env, run_id)

    field = env.user.find(marker=f"user-notes:{run_id}")
    field.trigger("focus")
    field.trigger("blur")
    await settle(env)

    assert notes.stat().st_mtime == before


async def test_a_summary_without_its_transcript_still_offers_the_transcript_tab(env: Env) -> None:
    summary = Summary(markdown="## Summary\n\nOk.", model="haiku", created=NOW)
    run_id = add_run(env, 1, notes=RunNotes(summary=summary)).id

    await select_run(env, run_id)

    tabs = [has_marker(env.user, f"tab-{key}") for key in ("summary", "transcript", "notes")]
    assert tabs == [True, True, True]


async def test_refused_notes_left_for_another_tab_hold_off_no_redraw_and_stay(env: Env) -> None:
    summary = Summary(markdown="## Summary\n\nFirst.", model="haiku", created=NOW)
    run_id = add_run(env, 1, notes=RunNotes(summary=summary)).id
    await _notes_tab(env, run_id)
    typed = await _type_too_much(env, run_id)
    env.user.find(marker="tab-summary").click()
    await settle(env)

    env.controller.actions.set_title(run_id, "Weekly sync")
    env.controller.runs.change_notes(
        run_id,
        lambda notes: notes.model_copy(
            update={"summary": summary.model_copy(update={"markdown": "## Summary\n\nSecond."})}
        ),
    )
    env.controller.guard.changed()

    await until(
        env,
        lambda: (
            [e.content for e in env.user.find(kind=ui.markdown).elements]
            == ["## Summary\n\nSecond."]
        ),
    )
    env.user.find(marker="tab-notes").click()
    await settle(env)
    assert _field_value(env, run_id) == typed


async def test_a_paste_too_long_reaches_the_app_which_refuses_it_with_a_message(env: Env) -> None:
    run_id = add_run(env, 1).id
    await _notes_tab(env, run_id)
    longest = int(element_of(env.user, f"user-notes:{run_id}", ui.textarea).props["maxlength"])

    assert longest > USER_NOTES_MAX
    bytes_of_a_letter = 3
    assert longest * bytes_of_a_letter < core.sio.eio.max_http_buffer_size
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type("x" * longest)
    field.trigger("blur")
    await settle(env)
    assert env.user.notify.contains("at most 200,000 characters")
    assert env.store.load_notes(run_id).user_notes == ""


async def _type_too_much(env: Env, run_id: str) -> str:
    typed = "x" * (USER_NOTES_MAX + 1)
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type(typed)
    field.trigger("blur")
    await settle(env)
    return typed


async def test_notes_refused_are_still_there_after_a_look_at_another_tab(env: Env) -> None:
    summary = Summary(markdown="## Summary\n\nOk.", model="haiku", created=NOW)
    run_id = add_run(env, 1, notes=RunNotes(summary=summary)).id
    await _notes_tab(env, run_id)
    typed = await _type_too_much(env, run_id)

    env.user.find(marker="tab-summary").click()
    await settle(env)
    env.user.find(marker="tab-notes").click()
    await settle(env)

    assert _field_value(env, run_id) == typed


async def test_notes_refused_are_still_there_after_another_recording_and_can_be_saved(
    env: Env,
) -> None:
    run_id, other = add_run(env, 1).id, add_run(env, 2).id
    await _notes_tab(env, run_id)
    typed = await _type_too_much(env, run_id)

    await select_run(env, other)
    assert _field_value(env, other) == ""
    await select_run(env, run_id)
    assert _field_value(env, run_id) == typed

    field = element_of(env.user, f"user-notes:{run_id}", ui.textarea)
    field.set_value("Shortened")
    env.user.find(marker=f"user-notes:{run_id}").trigger("blur")
    await settle(env)
    assert env.store.load_notes(run_id).user_notes == "Shortened"
    env.controller.actions.set_user_notes(run_id, "Written by another window")
    await until(env, lambda: _field_value(env, run_id) == "Written by another window")
    await select_run(env, other)
    await select_run(env, run_id)
    assert _field_value(env, run_id) == "Written by another window"


async def test_leaving_does_not_store_a_refused_text_over_newer_notes(env: Env) -> None:
    run_id, other = add_run(env, 1).id, add_run(env, 2).id
    await _notes_tab(env, run_id)
    full = [OSError("No space left on device")]

    def disk_full_once() -> None:
        if full:
            raise full.pop()

    env.store.switches.after_save_notes = disk_full_once
    field = env.user.find(marker=f"user-notes:{run_id}")
    field.type("Typed before the disk was full")
    field.trigger("blur")
    await settle(env)
    env.controller.actions.set_user_notes(run_id, "Written later by another window")

    await select_run(env, other)
    await select_run(env, run_id)

    assert env.store.load_notes(run_id).user_notes == "Written later by another window"
    assert _field_value(env, run_id) == "Typed before the disk was full"


async def test_deleting_a_recording_says_nothing_of_its_refused_notes(env: Env) -> None:
    run_id = add_run(env, 1).id
    add_run(env, 2)
    await _notes_tab(env, run_id)
    await _type_too_much(env, run_id)
    env.user.notify.messages.clear()

    env.controller.actions.delete_run(run_id)
    await until(env, lambda: not has_marker(env.user, f"user-notes:{run_id}"))

    assert not env.user.notify.contains("at most 200,000 characters")


async def test_a_refused_text_shortened_since_is_stored_on_leaving(env: Env) -> None:
    run_id, other = add_run(env, 1).id, add_run(env, 2).id
    await _notes_tab(env, run_id)
    await _type_too_much(env, run_id)
    element_of(env.user, f"user-notes:{run_id}", ui.textarea).set_value("Shortened")

    await select_run(env, other)

    assert env.store.load_notes(run_id).user_notes == "Shortened"
