"""Changes made elsewhere (another window, a vanished file) and how the page follows them."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_checks import old_runs, titled_and_shown
from ui_harness import (
    Env,
    echo_play,
    element_of,
    page_env,
    settle,
    transcribed_recording,
)


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_a_vanished_transcript_is_reported_once(env: Env) -> None:
    run_id = await transcribed_recording(env)
    (env.store.folders.run_dir(run_id) / "transcript.json").unlink()

    env.user.find(marker=f"copy:{run_id}").click()
    await settle()

    shown = [m for m in env.user.notify.messages if "missing or unreadable" in m]
    assert len(shown) == 1


async def test_a_title_that_was_not_touched_follows_the_one_saved_elsewhere(env: Env) -> None:
    field, info = await titled_and_shown(env)
    env.controller.actions.set_title(info.id, "Renamed elsewhere")

    await env.page.listing.refresh()
    await settle()

    renamed = element_of(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Renamed elsewhere"


async def test_a_title_field_that_was_left_follows_the_one_saved_elsewhere(env: Env) -> None:
    field, info = await titled_and_shown(env)
    env.user.find(marker=f"title:{info.id}").trigger("focus").trigger("blur")
    env.controller.actions.set_title(info.id, "Renamed elsewhere")

    await env.page.listing.refresh()
    await settle()

    renamed = element_of(env.user, f"title:{info.id}", ui.input)
    assert renamed is not field
    assert renamed.value == "Renamed elsewhere"


async def test_a_rename_made_in_another_window_shows_up_here(env: Env) -> None:
    run_id = await transcribed_recording(env)

    env.controller.actions.set_title(run_id, "Budget Q1")  # what another window does
    await settle()

    await env.user.should_see("Budget Q1")


async def test_a_recording_deleted_in_another_window_leaves_the_list_here(env: Env) -> None:
    first, second = old_runs(env, 2)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{second}").click()
    await settle()

    env.controller.actions.delete_run(second)
    await settle()

    await env.user.should_not_see(marker=f"run:{second}")
    await env.user.should_see(marker=f"title:{first}")


async def test_a_change_elsewhere_does_not_redraw_the_shown_recording(env: Env) -> None:
    run_id = await transcribed_recording(env)
    shown = env.user.find(marker=f"text:{run_id}").elements.pop().id

    await env.page.listing.refresh()  # what any job or recorder change of another recording causes
    await settle()

    assert env.user.find(marker=f"text:{run_id}").elements.pop().id == shown
