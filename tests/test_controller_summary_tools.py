import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import (
    fakes_of,
    rebuilt,
    recorded_run,
    running_controller,
    summarizer,
    transcribed_run,
)
from fake_services import Hold
from fakes import FakeClock
from hang_guards import WAIT_S, joined, threads_end, wait_until

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.summaries import CODEX_DEFAULT_MODEL, SummaryChoice
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def test_claude_code_summarizes_with_its_model_unless_another_tool_is_chosen(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    controller.summaries.set_tool_model("sonnet")

    notes = controller.summaries.summarize(run_id)

    assert summarizer(controller).calls[-1][1] == SummaryChoice(tool="claude", model="sonnet")
    assert notes.summary is not None
    assert notes.summary.model == "sonnet"


def test_the_chosen_tool_and_its_model_write_the_summary_and_are_kept(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    controller.summaries.set_tool("pi")
    controller.summaries.set_tool_model("  anthropic/sonnet ")

    notes = controller.summaries.summarize(run_id)

    choice = SummaryChoice(tool="pi", model="anthropic/sonnet")
    assert summarizer(controller).calls[-1][1] == choice
    assert notes.summary is not None
    assert notes.summary.model == "Pi (anthropic/sonnet)"
    assert rebuilt(controller._s).summaries.choice == choice


def test_each_tool_keeps_its_own_model(controller: AppController) -> None:
    summaries = controller.summaries
    summaries.set_tool("codex")
    summaries.set_tool_model("gpt-x")
    summaries.set_tool("openclaw")
    summaries.set_tool_model("ollama/qwen3")
    summaries.set_tool("codex")

    assert summaries.choice == SummaryChoice(tool="codex", model="gpt-x")
    summaries.set_tool_model("")
    assert summaries.choice == SummaryChoice(tool="codex", model=CODEX_DEFAULT_MODEL)


@pytest.mark.parametrize("model", ["gpt & calc", "a b", "x;y", "%PATH%"])
def test_a_model_name_with_other_characters_is_refused(
    controller: AppController, model: str
) -> None:
    controller.summaries.set_tool("codex")

    with pytest.raises(ValueError, match="model name"):
        controller.summaries.set_tool_model(model)

    assert controller.summaries.choice == SummaryChoice(tool="codex", model=CODEX_DEFAULT_MODEL)


def test_claude_code_takes_any_model_id_and_haiku_when_none_is_given(
    controller: AppController,
) -> None:
    summaries = controller.summaries
    assert summaries.choice == SummaryChoice(tool="claude", model="haiku")

    summaries.set_tool_model(" claude-opus-5-5 ")
    assert summaries.choice == SummaryChoice(tool="claude", model="claude-opus-5-5")
    assert rebuilt(controller._s).summaries.choice == summaries.choice

    summaries.set_tool_model("")
    assert summaries.choice == SummaryChoice(tool="claude", model="haiku")
    assert controller.settings.summary_model == "haiku"  # what an older version reads, too


def test_a_model_left_empty_by_hand_in_the_settings_file_is_haiku(
    controller: AppController,
) -> None:
    controller._s.settings_store.save(controller.settings.model_copy(update={"summary_model": ""}))

    assert rebuilt(controller._s).summaries.choice == SummaryChoice(tool="claude", model="haiku")


def test_codex_starts_with_a_model_of_its_own_and_pi_with_the_tools_default(
    controller: AppController,
) -> None:
    summaries = controller.summaries
    summaries.set_tool("codex")
    assert summaries.choice == SummaryChoice(tool="codex", model=CODEX_DEFAULT_MODEL)
    summaries.set_tool("pi")
    assert summaries.choice == SummaryChoice(tool="pi")


def test_the_users_own_command_is_kept(controller: AppController) -> None:
    controller.summaries.set_tool("custom")
    controller.summaries.set_command("  my-summarizer --fast  ")

    assert controller.summaries.choice == SummaryChoice(
        tool="custom", command="my-summarizer --fast"
    )
    assert rebuilt(controller._s).summaries.choice.command == "my-summarizer --fast"


def test_a_command_with_an_unclosed_quote_is_refused(controller: AppController) -> None:
    with pytest.raises(ValueError, match="quote"):
        controller.summaries.set_command('my-summarizer "open')

    assert controller.summaries.choice.command == ""


def test_the_users_own_command_must_be_entered_before_it_summarizes(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    controller.summaries.set_tool("custom")

    with pytest.raises(
        InvalidTransitionError, match=r"^Enter the command that summarizes in the settings first\.$"
    ):
        controller.summaries.summarize(run_id)

    assert summarizer(controller).calls == []


@pytest.mark.parametrize("line", ["my-summarizer\x00 --fast", "my-summarizer\n--fast"])
def test_a_command_with_control_characters_is_refused(controller: AppController, line: str) -> None:
    with pytest.raises(
        ValueError,
        match=r"^The command may not hold control characters: write it on one line\.$",
    ):
        controller.summaries.set_command(line)

    assert controller.summaries.choice.command == ""


def test_another_recording_is_summarized_while_one_is(controller: AppController) -> None:
    first, second = transcribed_run(controller), transcribed_run(controller)
    fake = summarizer(controller)
    fake.hold = threading.Event()

    with threads_end():
        for run_id in (first, second):
            threading.Thread(target=controller.summaries.summarize, args=(run_id,)).start()
        try:
            wait_until(lambda: len(fake.calls) == 2, what="the second summary call")
            with pytest.raises(InvalidTransitionError, match="already being summarized"):
                controller.summaries.summarize(first)
        finally:
            fake.hold.set()


def test_no_summary_is_written_while_the_recording_is_transcribed_again(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    controller.actions.transcribe(run_id)  # queued: no job runs here

    with pytest.raises(InvalidTransitionError, match=r"^Wait for the transcription to finish"):
        controller.summaries.summarize(run_id)

    assert summarizer(controller).calls == []


def test_no_summary_starts_while_a_transcription_is_being_queued(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    hold = Hold()
    fakes_of(controller).store.switches.before_save_status = hold.block
    queuer = threading.Thread(target=controller.actions.transcribe, args=(run_id,))
    queuer.start()
    try:
        assert hold.started.wait(WAIT_S)
        with pytest.raises(InvalidTransitionError, match=r"^Wait for the transcription to finish"):
            controller.summaries.summarize(run_id)
    finally:
        hold.release.set()
        joined(queuer)
    assert summarizer(controller).calls == []


def test_a_recording_is_not_transcribed_again_while_its_summary_is_written(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    fake = summarizer(controller)
    fake.hold = threading.Event()

    with threads_end():
        threading.Thread(target=controller.summaries.summarize, args=(run_id,)).start()
        try:
            wait_until(lambda: len(fake.calls) == 1, what="the first summary call")
            with pytest.raises(InvalidTransitionError, match=r"^Wait for the summary"):
                controller.actions.transcribe(run_id)
        finally:
            fake.hold.set()

    controller.actions.transcribe(run_id)
    assert controller.runs.statuses()[run_id].state is JobState.QUEUED


def test_a_language_pyscribe_does_not_name_is_passed_on_as_written(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    utterances = (Utterance(start=0, end=1, speaker="Speaker 1", text="Allegra"),)
    transcript = Transcript(utterances=utterances, model="german-turbo", language="rm")
    controller._s.store.save_transcript(run_id, transcript)

    controller.summaries.summarize(run_id)

    assert summarizer(controller).calls[-1][2] == "rm"


def test_summarizing_before_transcribing_says_so(controller: AppController) -> None:
    run_id = recorded_run(controller)

    with pytest.raises(
        InvalidTransitionError,
        match=r"^Transcribe the recording first; the summary is written from the transcript\.$",
    ):
        controller.summaries.summarize(run_id)


def test_a_model_set_back_to_the_default_is_not_stored(controller: AppController) -> None:
    controller.summaries.set_tool("pi")
    controller.summaries.set_tool_model("anthropic/sonnet")

    controller.summaries.set_tool_model("")

    assert rebuilt(controller._s).summaries.choice == SummaryChoice(tool="pi")
    assert controller._s.settings_store.load().summary_tool_models == {}
