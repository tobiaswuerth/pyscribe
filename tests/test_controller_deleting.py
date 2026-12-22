import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import recorded_run, running_controller
from fakes import (
    FakeClock,
)
from hang_guards import joined, threads_end, wait_until

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_audio_can_be_deleted_once_a_transcript_exists(controller: AppController) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()

    with pytest.raises(InvalidTransitionError, match="transcribed"):
        controller.actions.delete_audio(run_id)
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo")
    transcript = Transcript(utterances=(utterance,), model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)
    controller.actions.delete_audio(run_id)

    [view] = controller.runs.views()
    assert view.info is not None
    assert view.info.audio_deleted
    assert controller.runs.transcript_text(run_id) is not None
    with pytest.raises(InvalidTransitionError, match="audio of this recording was deleted"):
        controller.actions.transcribe(run_id)


def test_entry_cannot_be_deleted_while_recording_or_transcribing(controller: AppController) -> None:
    run_id = controller.recording.start()
    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.actions.delete_run(run_id)
    controller.recording.stop()

    with pytest.raises(InvalidTransitionError, match="Abort"):
        controller.actions.delete_run(run_id)
    controller.actions.abort(run_id)
    controller.actions.delete_run(run_id)

    assert controller.runs.views() == []
    assert run_id not in controller.runs.statuses()


def test_deleting_a_recording_another_window_deleted_says_so(controller: AppController) -> None:
    run_id = recorded_run(controller)
    controller.actions.delete_run(run_id)

    outcome = controller.several.delete([run_id])

    assert outcome.skipped == ((run_id, "It was deleted already."),)


def test_whatever_is_asked_of_a_deleted_recording_says_that_it_was_deleted(
    controller: AppController,
) -> None:
    run_id = recorded_run(controller)
    controller.actions.delete_run(run_id)

    assert controller.several.transcribe([run_id]).skipped == ((run_id, "It was deleted already."),)
    assert controller.several.delete_audio([run_id]).skipped == (
        (run_id, "It was deleted already."),
    )
    with pytest.raises(RunStoreError, match=r"^It was deleted already\.$"):
        controller.summaries.summarize(run_id)


def test_a_recording_is_deleted_once_nothing_reads_its_audio(controller: AppController) -> None:
    run_id = recorded_run(controller)
    store = controller._s.store

    def being_deleted() -> bool:
        try:
            with store.audio.reading(run_id):
                return False
        except FileNotFoundError:
            return True

    with threads_end():
        with store.audio.reading(run_id):
            deleter = threading.Thread(target=controller.actions.delete_run, args=(run_id,))
            deleter.start()
            wait_until(being_deleted, what="the run to be deleted")
            assert store.folders.run_dir(run_id).exists()
        joined(deleter)

    assert not store.folders.run_dir(run_id).exists()
