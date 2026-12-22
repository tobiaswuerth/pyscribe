import asyncio
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from hang_guards import poll
from nicegui import ui
from samples import NOW
from ui_checks import old_runs, open_settings
from ui_harness import (
    Env,
    add_run,
    done_status,
    echo_play,
    element_of,
    elements_marked,
    hides,
    labels_in,
    long_transcript,
    page_env,
    reload_folder,
    sees,
    select_run,
    settle,
    transcribed_recording,
    until,
)

from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.summary.prompt import Notes


@pytest.fixture
async def env(tmp_path: Path) -> AsyncIterator[Env]:
    async for e in page_env(tmp_path, echo_play):
        yield e


async def test_a_summary_names_the_entry_and_can_be_copied(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)

    user.find(marker=f"summarize:{run_id}").click()

    await until(env, lambda: user.notify.contains("Summary of \u201cPlan für Q1\u201d ready"))
    await settle(env)
    await sees(user, "Plan für Q1")
    await sees(user, "Summarize again")
    await sees(user, marker=f"summary:{run_id}")
    user.find(marker=f"copy-summary:{run_id}").click()
    await settle(env)
    assert env.clipboard.texts[-1] == "## Summary\n\nÜbersicht."


async def test_a_summary_nested_too_deep_to_format_is_shown_as_written(env: Env) -> None:
    markdown = "> " * 400 + "Budget"
    summary = Summary(markdown=markdown, model="haiku", created=NOW)
    info = add_run(
        env,
        1,
        transcript=long_transcript(),
        status=done_status(),
        notes=RunNotes(summary=summary),
    )

    await select_run(env, info.id)

    assert element_of(env.user, f"summary:{info.id}", ui.label).text == markdown


async def test_a_failed_summary_explains_why(env: Env) -> None:
    run_id = await transcribed_recording(env)
    env.summarizer.error = "Not logged in · Please run /login"

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(env, lambda: env.user.notify.contains("Not logged in"))
    assert env.store.load_notes(run_id).summary is None


async def test_pressing_summarize_keeps_a_summary_written_a_moment_before(env: Env) -> None:
    run_id = await transcribed_recording(env)
    written = Summary(markdown="## Plan\n\nGo.", model="haiku", created=NOW)

    env.store.save_notes(run_id, RunNotes(summary=written))
    env.user.find(marker=f"summarize:{run_id}").click()

    await until(env, lambda: env.user.notify.contains("This recording was summarized meanwhile."))
    assert env.summarizer.calls == []
    assert env.store.load_notes(run_id).summary == written


async def test_summarizing_again_replaces_the_summary(env: Env) -> None:
    run_id = await transcribed_recording(env)
    env.user.find(marker=f"summarize:{run_id}").click()
    await sees(env.user, "Summarize again")
    env.summarizer.notes = Notes("Plan für Q2", "## Summary\n\nNeu geschrieben.")

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(env, lambda: len(env.summarizer.calls) == 2)
    await sees(env.user, "Neu geschrieben.")


async def test_the_markdown_note_is_copied(env: Env) -> None:
    run_id = await transcribed_recording(env)

    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle(env)

    note = env.clipboard.texts[-1]
    assert note.startswith("---\ntitle: ")
    assert "## Transcript\n\n**Speaker 1**" in note
    assert env.user.notify.contains("Markdown note copied")


async def test_a_second_summary_request_is_refused_while_one_runs(env: Env) -> None:
    run_id = await transcribed_recording(env)
    slow = env.summarizer
    slow.hold = threading.Event()
    first = asyncio.create_task(env.page.commands.summarize(run_id))
    await poll(slow.started.is_set)

    await env.page.commands.summarize(run_id)  # another window (or tab) pressing Summarize

    assert env.user.notify.contains("already being summarized")
    slow.hold.set()
    await first
    assert len(slow.calls) == 1
    assert env.store.load_notes(run_id).summary is not None


async def test_a_note_that_cannot_be_built_is_explained_instead_of_copied(env: Env) -> None:
    run_id = await transcribed_recording(env)
    env.store.switches.info_error = OSError(f"cannot read {run_id}")
    env.user.find(marker=f"copy-md:{run_id}").click()
    await settle(env)

    await until(env, lambda: env.user.notify.contains(f"cannot read {run_id}"))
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
        buttons = elements_marked(user, lambda m: m == f"summarize:{run_id}")
        return any(b.props.get("loading") for b in buttons if isinstance(b, ui.button))

    assert not loading()
    first = asyncio.create_task(env.page.commands.summarize(run_id))
    await poll(slow.started.is_set)
    assert loading()

    await env.page.commands.summarize(run_id)
    await settle(env)

    assert loading()
    slow.hold.set()
    await first
    await settle(env)
    assert not loading()


async def test_a_failed_summary_ends_the_loading_state(env: Env) -> None:
    user = env.user
    run_id = await transcribed_recording(env)
    env.summarizer.error = "Not logged in"

    await env.page.commands.summarize(run_id)
    await settle(env)

    await until(env, lambda: user.notify.contains("Not logged in"))
    button = element_of(user, f"summarize:{run_id}", ui.button)
    assert not button.props.get("loading")


async def test_a_summary_is_shown_without_a_card_heading_because_it_brings_its_own(
    env: Env,
) -> None:
    summary = Summary(markdown="## Summary\n\nÜbersicht.", model="haiku", created=NOW)
    info = add_run(env, 1, transcript=long_transcript(), notes=RunNotes(summary=summary))

    await select_run(env, info.id)

    headings = [
        label
        for label in env.user.find(kind=ui.label).elements
        if label.text == "Notes" and "ps-tab" not in label.classes
    ]
    assert headings == []
    assert [e.content for e in env.user.find(kind=ui.markdown).elements] == [summary.markdown]


async def test_a_summary_is_not_paid_for_when_the_notes_file_cannot_be_read(env: Env) -> None:
    run_id = await transcribed_recording(env)
    (env.store.folders.run_dir(run_id) / "notes.json").write_text("{broken", encoding="utf-8")

    env.user.find(marker=f"summarize:{run_id}").click()

    await until(env, lambda: env.user.notify.contains("notes.json"))
    assert env.summarizer.calls == []
    assert not env.user.notify.contains("validation")


async def test_the_claude_model_chosen_in_the_settings_is_named_on_the_summary(env: Env) -> None:
    info = add_run(env, 1, transcript=long_transcript(), status=done_status())
    await select_run(env, info.id)
    await open_settings(env)

    env.user.find(marker="summary-tool-model").clear().type("sonnet").trigger("keydown.enter")
    await settle(env)
    assert env.controller.summaries.choice.model == "sonnet"
    env.user.find(marker="settings-close").click()
    await settle(env)
    env.user.find(marker=f"summarize:{info.id}").click()
    await until(env, lambda: env.store.load_notes(info.id).summary is not None)
    await settle(env)

    assert "Claude Sonnet" in labels_in(env.user, f"meta:{info.id}")


async def test_markdown_is_offered_only_when_there_is_something_to_copy(env: Env) -> None:
    [run_id] = old_runs(env, 1)
    reload_folder(env.user)
    await settle(env)
    env.user.find(marker=f"run:{run_id}").click()
    await settle(env)
    await sees(env.user, marker=f"delete:{run_id}")

    await hides(env.user, marker=f"copy-md:{run_id}")

    env.store.save_notes(
        run_id, RunNotes(summary=Summary(markdown="M", model="sonnet", created=NOW))
    )
    reload_folder(env.user)
    await settle(env)
    await sees(env.user, marker=f"copy-md:{run_id}")
