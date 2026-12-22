import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import running_controller, summarizer, transcribed_run
from fake_core import ScriptedJob, ScriptedRunner
from fakes import FakeClock
from hang_guards import WAIT_S, joined, threads_end, wait_until

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, JobState
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def test_a_recording_whose_summary_is_being_written_is_not_deleted(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    fake = summarizer(controller)
    fake.hold = threading.Event()
    with threads_end():
        writing = threading.Thread(target=controller.summaries.summarize, args=(run_id,))
        writing.start()
        assert fake.started.wait(WAIT_S)

        with pytest.raises(InvalidTransitionError, match="Wait for the summary"):
            controller.actions.delete_run(run_id)

        fake.hold.set()
        joined(writing)

    [view] = controller.runs.views()
    assert view.notes.summary is not None


def test_a_recording_is_summarized_once_at_a_time_and_transcribed_after(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    fake = summarizer(controller)
    fake.hold = threading.Event()
    with threads_end():
        writing = threading.Thread(target=controller.summaries.summarize, args=(run_id,))
        writing.start()
        assert fake.started.wait(WAIT_S)

        with pytest.raises(InvalidTransitionError, match="already being summarized"):
            controller.summaries.summarize(run_id)
        with pytest.raises(InvalidTransitionError, match="Wait for the summary to be written"):
            controller.actions.transcribe(run_id)

        fake.hold.set()
        joined(writing)

    assert len(fake.calls) == 1
    controller.actions.transcribe(run_id)
    status = controller._s.jobs.watch.status(run_id)
    assert status is not None
    assert status.state is JobState.QUEUED


def test_a_recording_is_summarized_only_once_its_transcription_has_ended(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    jobs = controller._s.jobs
    jobs.enqueue(run_id, TranscriptionOptions(), ScriptedRunner(ScriptedJob()))
    wait_until(
        lambda: jobs.watch.status(run_id) is not None, what="the job to be known to the manager"
    )

    with pytest.raises(InvalidTransitionError, match="Wait for the transcription to finish"):
        controller.summaries.summarize(run_id)

    controller.actions.abort(run_id)
    wait_until(
        lambda: (status := jobs.watch.status(run_id)) is not None and status.state in FINISHED,
        what="the job to finish",
    )
    assert controller.summaries.summarize(run_id).summary is not None
