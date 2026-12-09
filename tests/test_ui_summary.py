"""Summaries on the page: asking for one, its loading state and its failures."""

import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from nicegui import ui
from ui_checks import hint, old_runs, open_settings
from ui_harness import (
    NOW,
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    label_texts,
    long_transcript,
    page_env,
    poll,
    select_run,
    settle,
    transcribed_recording,
    until,
)

from pyscribe.domain.notes import RunNotes, Summary


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_a_summary_names_the_entry_and_can_be_copied(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)

    user.find(marker=f"summarize:{run_id}").click()

    await until(lambda: user.notify.contains("Summary of 'Plan für Q1' ready"), deadline_s=10)
    await settle()
    await user.should_see("Plan für Q1")  # the title, in the list and the heading
    await user.should_see("Summarize again")
    await user.should_see(marker=f"summary:{run_id}")
    user.find(marker=f"copy-summary:{run_id}").click()
    await settle()
    assert env.clipboard.texts[-1] == "## Summary\n\nÜbersicht."


async def test_a_failed_summary_explains_why(env: Env) -> None:
    run_id = await transcribed_recording(env)
    env.summarizer.error = "Not logged in · Please run /login"

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(lambda: env.user.notify.contains("Not logged in"), deadline_s=10)
    assert env.store.load_notes(run_id).summary is None


async def test_the_markdown_note_is_copied(env: Env) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle()

    note = env.clipboard.texts[-1]
    assert note.startswith("---\ntitle: ")
    assert "## Transcript\n\n**Speaker 1**" in note
    assert env.user.notify.contains("Markdown note copied")


async def test_a_second_summary_request_is_refused_while_one_runs(env: Env) -> None:
    run_id = await transcribed_recording(env)
    slow = env.summarizer
    slow.hold = threading.Event()
    first = asyncio.create_task(env.page.commands.summarize(run_id))
    await poll(slow.started.is_set, deadline_s=10)

    await env.page.commands.summarize(run_id)  # another window (or tab) pressing Summarize

    assert env.user.notify.contains("already being summarized")
    slow.hold.set()
    await first
    assert len(slow.calls) == 1
    assert env.store.load_notes(run_id).summary is not None


async def test_a_note_that_cannot_be_built_is_explained_instead_of_copied(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await transcribed_recording(env)

    def unreadable(run_id: str) -> str:
        msg = f"cannot read {run_id}"
        raise OSError(msg)

    monkeypatch.setattr(env.controller.notes, "markdown", unreadable)
    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle()

    assert env.user.notify.contains(f"cannot read {run_id}")
    assert env.clipboard.texts == []


async def test_the_summary_is_shown_as_markdown(env: Env) -> None:
    user = env.user
    summary = Summary(markdown="## Plan\n\nBudget **ok**", model="sonnet", created=NOW)
    info = add_run(env, 1, transcript=long_transcript(), notes=RunNotes(summary=summary))

    await select_run(env, info.id)

    markdown = [e.content for e in user.find(kind=ui.markdown).elements]
    assert markdown == ["## Plan\n\nBudget **ok**"]


async def test_a_summary_shows_loading_and_a_refused_second_press_keeps_it(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)
    slow = env.summarizer
    slow.hold = threading.Event()

    def loading() -> bool:
        return bool(element_of(user, f"summarize:{run_id}", ui.button).props.get("loading"))

    assert not loading()
    first = asyncio.create_task(env.page.commands.summarize(run_id))
    await poll(slow.started.is_set, deadline_s=10)
    assert loading()

    await env.page.commands.summarize(run_id)  # refused: one summary is running already
    await settle()

    assert loading()
    slow.hold.set()
    await first
    await settle()
    assert not loading()


async def test_a_failed_summary_ends_the_loading_state(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)
    env.summarizer.error = "Not logged in"

    await env.page.commands.summarize(run_id)
    await settle()

    assert user.notify.contains("Not logged in")
    button = element_of(user, f"summarize:{run_id}", ui.button)
    assert not button.props.get("loading")


async def test_a_summary_card_is_labelled_notes_because_the_summary_brings_its_own_heading(
    env: Env,
) -> None:
    summary = Summary(markdown="## Summary\n\nÜbersicht.", model="haiku", created=NOW)
    info = add_run(env, 1, transcript=long_transcript(), notes=RunNotes(summary=summary))

    await select_run(env, info.id)

    assert "Notes" in label_texts(env.user)
    assert "Summary" not in label_texts(env.user)
    assert [e.content for e in env.user.find(kind=ui.markdown).elements] == [summary.markdown]


async def test_a_summary_is_not_paid_for_when_the_notes_file_cannot_be_read(env: Env) -> None:
    run_id = await transcribed_recording(env)
    (env.store.folders.run_dir(run_id) / "notes.json").write_text("{broken", encoding="utf-8")

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(lambda: env.user.notify.contains("notes.json"), deadline_s=10)
    assert env.summarizer.calls == []
    assert not env.user.notify.contains("validation")


async def test_the_summarize_hint_names_the_claude_model_chosen_in_the_settings(env: Env) -> None:
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    await open_settings(env)

    element_of(env.user, "summary-model", ui.select).set_value("sonnet")
    await settle()

    assert env.controller.summaries.model == "sonnet"
    assert "Sonnet" in hint(env.user, f"summarize:{info.id}")


async def test_markdown_is_offered_only_when_there_is_something_to_copy(env: Env) -> None:
    [run_id] = old_runs(env, 1)
    env.user.find(marker="refresh-runs").click()
    await settle()
    env.user.find(marker=f"run:{run_id}").click()
    await settle()
    await env.user.should_see(marker=f"delete:{run_id}")

    await env.user.should_not_see(marker=f"copy-md:{run_id}")

    env.store.save_notes(
        run_id, RunNotes(summary=Summary(markdown="M", model="sonnet", created=NOW))
    )
    env.user.find(marker="refresh-runs").click()
    await settle()
    await env.user.should_see(marker=f"copy-md:{run_id}")
