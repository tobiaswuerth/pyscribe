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
    page_env,
    select_run,
    settle,
    start_recording,
    until,
)

from pyscribe.domain.notes import USER_NOTES_MAX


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
