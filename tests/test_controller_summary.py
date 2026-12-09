"""The controller's summaries: saving one, the title it gives, and one at a time."""

import sys
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from controller_harness import (
    NOW,
    corrupt,
    rebuilt,
    running_controller,
    summarizer,
    transcribed_run,
)
from fakes import (
    WAIT_S,
    FakeClock,
    wait_until,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.storage.runs import RunStoreError
from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import Runner
from pyscribe.summary.summarizers import Summarizers
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_a_summary_is_saved_and_names_the_entry(controller: AppController) -> None:
    run_id = transcribed_run(controller)

    notes = controller.summaries.summarize(run_id)

    [(text, choice, language)] = summarizer(controller).calls
    assert text == "[00:00:00] Speaker 1: Hallo zusammen\n[00:00:02] Speaker 2: Grüezi\n"
    assert choice == SummaryChoice("claude", "haiku")
    assert language == "German"  # the language the meeting was transcribed in, by name
    [view] = controller.runs.views()
    assert view.notes == notes
    assert view.notes.title == "Plan für Q1"
    assert view.notes.summary is not None
    assert view.notes.summary.markdown == "## Summary\n\nÜbersicht."
    assert (view.notes.summary.model, view.notes.summary.created) == ("haiku", NOW)


class _Reentrant:
    """A summarizer that asks for a second summary of the same run while it writes the first."""

    controller: AppController
    """The controller built on this summarizer."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.calls = 0
        self.refusal = ""

    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes:
        del transcript, choice, language
        self.calls += 1
        if self.calls == 1:
            try:
                self.controller.summaries.summarize(self.run_id)
            except InvalidTransitionError as error:
                self.refusal = str(error)
        return Notes("T", "M")


def test_only_one_summary_of_a_run_is_in_flight(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    summarizer = _Reentrant(run_id)
    controller = summarizer.controller = rebuilt(replace(controller._s, summarizer=summarizer))

    controller.summaries.summarize(run_id)

    assert summarizer.refusal == (
        "This recording is already being summarized; wait for it to finish."
    )
    assert summarizer.calls == 1
    controller.summaries.summarize(run_id)  # the slot was released
    assert summarizer.calls == 2


def test_the_slot_is_released_when_claude_fails(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    summarizer(controller).error = "Overloaded"
    with pytest.raises(SummaryError):
        controller.summaries.summarize(run_id)
    summarizer(controller).error = None

    controller.summaries.summarize(run_id)

    assert controller.runs.views()[0].notes.summary is not None


def test_summarizing_needs_a_transcript(controller: AppController) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()

    with pytest.raises(InvalidTransitionError, match="Transcribe"):
        controller.summaries.summarize(run_id)


def test_shutdown_ends_a_running_summary_first(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    controller = rebuilt(replace(controller._s, stop_summaries=lambda: order.append("summaries")))
    controller.recording.start()

    def disk_full() -> RunInfo:
        order.append("recording")
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(controller._s.recorder, "stop", disk_full)

    with pytest.raises(OSError, match="No space"):
        controller.shutdown()

    assert order == ["summaries", "recording"]


def test_closing_the_app_ends_a_summary_that_is_still_running(
    controller: AppController, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run_id = transcribed_run(controller)
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")  # the fake sleeps 8 s
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    claude = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
    summarizers = Summarizers(Runner(timeout_s=WAIT_S), {"claude": claude})
    controller = rebuilt(
        replace(controller._s, summarizer=summarizers, stop_summaries=summarizers.shutdown)
    )
    errors: list[SummaryError] = []

    def summarize() -> None:
        try:
            controller.summaries.summarize(run_id)
        except SummaryError as error:
            errors.append(error)

    worker = threading.Thread(target=summarize)
    worker.start()
    wait_until(started.exists)

    controller.shutdown()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert [str(e) for e in errors] == [
        "PyScribe is closing; the summary was stopped. Summarize again after the next start."
    ]
    assert controller.runs.views()[0].notes.summary is None


def test_an_unreadable_transcript_is_explained_without_calling_claude(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    corrupt(controller, run_id, "transcript.json")

    for read in (
        controller.summaries.summarize,
        controller.runs.transcript_text,
        controller.runs.details,
    ):
        with pytest.raises(RunStoreError, match=r"transcript\.json.*fix or delete it"):
            read(run_id)

    assert summarizer(controller).calls == []
