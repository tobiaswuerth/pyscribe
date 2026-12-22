from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from controller_harness import fakes_of, running_controller, transcribed_run, with_hub
from fakes import (
    FakeClock,
    FakeHub,
)

from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.runs import MISSING_TRANSCRIPT


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_an_entry_can_be_transcribed_with_another_model(controller: AppController) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()

    controller.actions.transcribe(run_id, model="parakeet-cpu")

    status = controller.runs.statuses()[run_id]
    assert status.model == "parakeet-cpu"
    options = controller.settings.transcription.options
    assert options.model == "german-turbo"
    controller.transcription.set_language("en")
    with pytest.raises(ValueError, match="does not transcribe English"):
        controller.actions.transcribe(run_id, model="german-turbo")


def test_one_recording_can_be_transcribed_in_another_language(controller: AppController) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()
    before = controller.settings

    with pytest.raises(ValueError, match="does not transcribe German"):
        controller.actions.transcribe(run_id, model="english-distil")
    controller.actions.transcribe(run_id, model="english-distil", language="en")

    assert controller.runs.statuses()[run_id].model == "english-distil"
    assert controller.settings == before


def test_details_count_words_speakers_and_audio(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    [track] = controller._s.store.load_info(run_id).tracks
    (controller.runs.run_dir(run_id) / track.file).write_bytes(bytes(1234))

    details = controller.runs.details(run_id)

    assert (details.words, details.speakers) == (3, 2)
    assert details.audio_bytes == 1234
    assert details.transcript is not None


@pytest.mark.parametrize("auto", [True, False])
def test_an_imported_file_is_transcribed_only_when_automatic(
    controller: AppController, tmp_path: Path, *, auto: bool
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    controller.transcription.set_auto_transcribe(enabled=auto)

    saved = controller.actions.import_file(source)

    assert (saved.info.id in controller.runs.statuses()) is auto
    assert saved.problem is None


def test_a_recording_without_transcript_has_no_words_or_speakers(
    controller: AppController,
) -> None:
    controller.transcription.set_auto_transcribe(enabled=False)
    run_id = controller.recording.start()
    controller.recording.stop()

    details = controller.runs.details(run_id)

    assert details.transcript is None
    assert (details.words, details.speakers) == (0, 0)


@pytest.mark.parametrize("how", ["stop", "import"])
def test_a_refused_transcription_still_reports_the_audio_as_saved(
    controller: AppController, tmp_path: Path, how: str
) -> None:
    controller = with_hub(controller, FakeHub(token=None), tmp_path)
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    if how == "stop":
        controller.recording.start()
        saved = controller.recording.stop()
    else:
        saved = controller.actions.import_file(source)

    assert saved.problem is not None
    assert saved.problem.startswith("The audio is saved but was not transcribed. ")
    assert "Hugging Face token" in saved.problem
    assert saved.problem.endswith(" Then press Transcribe.")
    [view] = controller.runs.views()
    assert view.id == saved.info.id
    assert view.info is not None
    assert view.status is None


def test_a_transcription_that_cannot_be_queued_is_reported_with_the_saved_audio(
    controller: AppController,
) -> None:
    controller.recording.start()
    fakes_of(controller).store.switches.save_status_error = OSError("No space left on device")

    saved = controller.recording.stop()

    assert saved.problem is not None
    assert "audio is saved" in saved.problem
    assert "No space left on device" in saved.problem


def test_a_missing_transcript_cannot_be_copied(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    (controller.runs.run_dir(run_id) / "transcript.json").unlink()

    with pytest.raises(RunStoreError, match=MISSING_TRANSCRIPT):
        controller.runs.transcript_text(run_id)


@pytest.mark.parametrize(
    ("name", "message"),
    [("missing.wav", "No file at"), ("", "relative to the folder PyScribe was started in")],
)
def test_an_import_names_what_is_wrong_with_the_path(
    controller: AppController, tmp_path: Path, name: str, message: str
) -> None:
    source = tmp_path / name if name else Path("some") / "file.wav"

    with pytest.raises(ValueError, match=message):
        controller.actions.import_file(source)


def test_a_folder_is_not_imported_as_a_file(controller: AppController, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No file at"):
        controller.actions.import_file(tmp_path)
