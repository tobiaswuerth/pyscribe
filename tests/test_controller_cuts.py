from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import recorded_run, running_controller, summarizer, transcribed_run
from fakes import FakeClock

from pyscribe.domain.cuts import Cut
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.runs import RunStoreError
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def _lasting_ten_seconds(controller: AppController, run_id: str) -> str:
    store = controller._s.store
    store.save_info(store.load_info(run_id).model_copy(update={"duration_s": 10.0}))
    return run_id


def _lines(controller: AppController, run_id: str) -> list[str]:
    transcript = controller.runs.details(run_id).transcript
    assert transcript is not None
    return [u.text for u in transcript.utterances]


def _text_file(controller: AppController, run_id: str) -> str:
    return controller._s.store.folders.read(run_id, "transcript.txt")


def test_a_cut_leaves_its_lines_out_of_all_made_of_the_transcript(
    controller: AppController,
) -> None:
    run_id = _lasting_ten_seconds(controller, transcribed_run(controller))

    controller.cuts.save(run_id, (Cut(start_s=1.5, end_s=3.5),), before=())

    store = controller._s.store
    assert store.load_info(run_id).cuts == (Cut(start_s=1.5, end_s=3.5),)
    assert _lines(controller, run_id) == ["Hallo zusammen"]
    assert "Grüezi" not in _text_file(controller, run_id)
    assert "Grüezi" not in controller.runs.transcript_text(run_id)
    controller.summaries.summarize(run_id)
    [(text, *_)] = summarizer(controller).calls
    assert "Grüezi" not in text
    saved = store.load_transcript(run_id)
    assert saved is not None
    assert [u.text for u in saved.utterances] == ["Hallo zusammen", "Grüezi"]


def test_a_part_restored_comes_back_everywhere(controller: AppController) -> None:
    run_id = _lasting_ten_seconds(controller, transcribed_run(controller))
    controller.cuts.save(run_id, (Cut(start_s=1.5, end_s=3.5),), before=())

    controller.cuts.save(run_id, (), before=(Cut(start_s=1.5, end_s=3.5),))

    assert controller._s.store.load_info(run_id).cuts == ()
    assert _lines(controller, run_id) == ["Hallo zusammen", "Grüezi"]
    assert "Grüezi" in _text_file(controller, run_id)


def test_a_transcript_written_after_a_cut_is_written_without_the_part(
    controller: AppController,
) -> None:
    run_id = _lasting_ten_seconds(controller, recorded_run(controller))
    controller.cuts.save(run_id, (Cut(start_s=1.5, end_s=3.5),), before=())
    utterances = (
        Utterance(start=0, end=1, speaker="Speaker 1", text="Hallo zusammen"),
        Utterance(start=2, end=3, speaker="Speaker 2", text="Grüezi"),
    )

    controller._s.store.save_transcript(
        run_id, Transcript(utterances=utterances, model="german-turbo", language="de")
    )

    assert "Grüezi" not in _text_file(controller, run_id)


def test_a_recording_is_cut_only_once_it_has_stopped(controller: AppController) -> None:
    run_id = controller.recording.start()

    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.cuts.save(run_id, (Cut(start_s=0.0, end_s=1.0),), before=())
    controller.recording.stop()


def test_a_cut_of_the_whole_recording_says_what_to_do_instead(controller: AppController) -> None:
    run_id = _lasting_ten_seconds(controller, transcribed_run(controller))

    with pytest.raises(ValueError, match="Leave some of the recording uncut"):
        controller.cuts.save(run_id, (Cut(start_s=0.0, end_s=10.0),), before=())


def test_a_cut_of_a_recording_with_a_damaged_transcript_names_it_and_changes_nothing(
    controller: AppController,
) -> None:
    run_id = _lasting_ten_seconds(controller, transcribed_run(controller))
    folder = controller._s.store.folders.run_dir(run_id)
    (folder / "transcript.json").write_text("{damaged", encoding="utf-8")

    with pytest.raises(RunStoreError, match=r"transcript\.json in .* cannot be read"):
        controller.cuts.save(run_id, (Cut(start_s=1.5, end_s=3.5),), before=())

    assert controller._s.store.load_info(run_id).cuts == ()


def test_a_cut_of_a_recording_deleted_meanwhile_says_so(controller: AppController) -> None:
    run_id = _lasting_ten_seconds(controller, transcribed_run(controller))
    controller._s.store.folders.delete(run_id)

    with pytest.raises(RunStoreError, match="no longer exists"):
        controller.cuts.save(run_id, (Cut(start_s=1.5, end_s=3.5),), before=())


def test_a_transcript_whose_recording_file_is_damaged_names_that_file(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    folder = controller._s.store.folders.run_dir(run_id)
    (folder / "recording.json").write_text("{damaged", encoding="utf-8")

    with pytest.raises(RunStoreError, match=r"recording\.json in .* cannot be read"):
        controller.runs.transcript(run_id)


def test_parts_changed_in_another_window_are_not_saved_over(controller: AppController) -> None:
    run_id = _lasting_ten_seconds(controller, recorded_run(controller))
    controller.cuts.save(run_id, (Cut(start_s=1.0, end_s=2.0),), before=())

    with pytest.raises(InvalidTransitionError, match="changed in another window"):
        controller.cuts.save(run_id, (Cut(start_s=5.0, end_s=6.0),), before=())

    assert controller._s.store.load_info(run_id).cuts == (Cut(start_s=1.0, end_s=2.0),)
