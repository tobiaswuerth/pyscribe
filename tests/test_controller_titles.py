from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import running_controller, summarizer, transcribed_run
from fakes import (
    FakeClock,
)

from pyscribe.domain.notes import TITLE_MAX
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.summaries import WORD_SLACK


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_a_summary_keeps_a_title_the_user_gave(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    controller.actions.set_title(run_id, "  Weekly sync  ")
    controller.summaries.set_tool_model("sonnet")

    controller.summaries.summarize(run_id)

    [view] = controller.runs.views()
    assert view.notes.title == "Weekly sync"
    assert summarizer(controller).calls[0][1] == SummaryChoice("claude", "sonnet")


def test_a_blank_title_clears_it_and_a_long_one_is_refused(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    controller.actions.set_title(run_id, "Call")
    controller.actions.set_title(run_id, "   ")

    assert controller.runs.views()[0].notes.title is None
    with pytest.raises(ValueError, match="at most 200"):
        controller.actions.set_title(run_id, "x" * 201)
    controller.actions.set_title(run_id, "x" * 200)
    assert controller.runs.views()[0].notes.title == "x" * 200


def test_a_title_with_half_a_character_keeps_the_rest(controller: AppController) -> None:
    run_id = transcribed_run(controller)

    controller.actions.set_title(run_id, "Budget \ud83d plan")

    assert controller.runs.views()[0].notes.title == "Budget ? plan"


def test_a_title_from_claude_is_cleaned_and_limited_like_a_typed_one(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    hostile = "Budget\n## Injected heading\n\n---\ntags: [evil]\x7f\x85" + "x" * 5_000_000
    summarizer(controller).notes = Notes(hostile, "## Summary\n\nOk.")

    controller.summaries.summarize(run_id)

    title = controller.runs.views()[0].notes.title
    assert title is not None
    assert title.startswith("Budget ## Injected heading --- tags: [evil] xxx")
    assert len(title) == 200
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in title)


def test_a_title_of_only_control_characters_leaves_the_entry_untitled(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    summarizer(controller).notes = Notes("\x7f\x85", "## Summary\n\nOk.")

    controller.summaries.summarize(run_id)

    assert controller.runs.views()[0].notes.title is None


def test_the_markdown_note_carries_title_summary_and_transcript(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    controller.summaries.summarize(run_id)

    note = controller.notes.markdown(run_id)

    assert note.startswith('---\ntitle: "Plan für Q1"\n')
    assert note.count("## Summary") == 1  # the summary brings its own heading
    assert "# Plan für Q1\n\n## Summary\n\nÜbersicht.\n\n## Transcript" in note
    assert note.endswith("**Speaker 2** · 00:00:02\nGrüezi\n")


def test_a_long_summary_title_is_cut_between_words(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    words = " ".join(["Quartalsplanung"] * 20)
    summarizer(controller).notes = Notes(words, "## Summary\n\nOk.")

    controller.summaries.summarize(run_id)

    title = controller.runs.views()[0].notes.title
    assert title is not None
    assert len(title) <= TITLE_MAX
    assert set(title.split()) == {"Quartalsplanung"}


def test_a_title_that_ends_exactly_at_the_limit_keeps_its_last_word(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    exact = "a" * (TITLE_MAX - 4) + " end"
    summarizer(controller).notes = Notes(exact + " more", "## Summary\n\nOk.")

    controller.summaries.summarize(run_id)

    assert controller.runs.views()[0].notes.title == exact


def test_a_title_as_long_as_the_limit_is_kept_whole(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    whole = "a" * (TITLE_MAX - 4) + " end"
    summarizer(controller).notes = Notes(whole, "## Summary\n\nOk.")

    controller.summaries.summarize(run_id)

    assert controller.runs.views()[0].notes.title == whole


def test_a_last_word_cut_at_forty_characters_is_dropped_and_one_longer_cut(
    controller: AppController,
) -> None:
    first, second = transcribed_run(controller), transcribed_run(controller)
    head = "a" * (TITLE_MAX - WORD_SLACK)
    summarizer(controller).notes = Notes(f"{head} {'b' * 60}", "## Summary\n\nOk.")
    controller.summaries.summarize(first)
    summarizer(controller).notes = Notes(f"{head[1:]} {'b' * 60}", "## Summary\n\nOk.")
    controller.summaries.summarize(second)

    titles = {view.id: view.notes.title for view in controller.runs.views()}

    assert titles[first] == head
    assert titles[second] == f"{head[1:]} {'b' * WORD_SLACK}"[:TITLE_MAX]
