import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import running_controller, summarizer, transcribed_run
from fakes import FakeClock
from hang_guards import WAIT_S, threads_end

from pyscribe.domain.errors import InvalidTransitionError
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
        writing.join(WAIT_S)
        assert not writing.is_alive()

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
        writing.join(WAIT_S)
        assert not writing.is_alive()

    assert len(fake.calls) == 1
