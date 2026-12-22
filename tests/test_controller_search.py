import os
from datetime import UTC, datetime
from pathlib import Path

from controller_harness import (
    corrupt,
    fakes_of,
    recorded_run,
    running_controller,
    transcribed_run,
)
from fakes import FakeClock

from pyscribe.domain.file_names import TRANSCRIPT_TXT
from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.domain.search import Where
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.ui.control.controller import AppController


def _found(controller: AppController, query: str) -> list[str]:
    return [hit.id for hit in controller.search.find(query, controller.runs.views())]


def _retranscribe(controller: AppController, run_id: str, text: str) -> None:
    utterances = (Utterance(start=0, end=1, speaker="Speaker 1", text=text),)
    transcript = Transcript(utterances=utterances, model="german-turbo", language="de")
    controller._s.store.save_transcript(run_id, transcript)


def test_a_word_of_the_transcript_finds_the_recording(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        spoken = transcribed_run(controller)
        recorded_run(controller)

        (hit,) = controller.search.find("ZUSAMMEN", controller.runs.views())

        assert hit.id == spoken
        assert hit.snippet is not None
        assert hit.snippet.where is Where.TRANSCRIPT
        assert "Hallo zusammen" in hit.snippet.text


def test_a_misspelled_word_finds_the_recording(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        spoken = transcribed_run(controller)

        assert _found(controller, "zusamen") == [spoken]
        assert _found(controller, "grezi") == [spoken]  # Grüezi
        assert _found(controller, "grzi") == []  # four letters: no typo is forgiven


def test_the_summary_and_the_title_are_searched(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = recorded_run(controller)
        created = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
        summary = Summary(
            markdown="## Decisions\n- Ship the roadmap", model="haiku", created=created
        )
        controller._s.store.save_notes(run_id, RunNotes(title="Kick-off", summary=summary))

        assert _found(controller, "roadmap") == [run_id]
        assert _found(controller, "kick") == [run_id]


def test_the_devices_and_the_date_are_searched(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = recorded_run(controller)

        assert _found(controller, "mic") == [run_id]
        assert _found(controller, "2026") == [run_id]


def test_a_changed_transcript_is_read_again(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        assert _found(controller, "zusammen") == [run_id]

        _retranscribe(controller, run_id, "Ganz andere Themen heute")

        assert _found(controller, "zusammen") == []
        assert _found(controller, "themen") == [run_id]


def test_an_unreadable_transcript_is_left_out_of_the_search_only(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        (controller.runs.run_dir(run_id) / TRANSCRIPT_TXT).write_bytes(b"\xff\xfe broken \x81")

        assert _found(controller, "zusammen") == []
        assert _found(controller, "mic") == [run_id]

        _retranscribe(controller, run_id, "Wieder lesbar")

        assert _found(controller, "lesbar") == [run_id]


def test_an_empty_query_finds_every_recording_in_list_order(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        first = recorded_run(controller)
        second = transcribed_run(controller)
        views = controller.runs.views()

        assert _found(controller, "  ") == [view.id for view in views]
        assert set(_found(controller, "")) == {first, second}


def test_a_transcript_is_read_again_only_once_it_changed(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        assert _found(controller, "zusammen") == [run_id]
        path = controller.runs.run_dir(run_id) / TRANSCRIPT_TXT
        stat = path.stat()
        path.write_bytes(path.read_bytes().replace(b"zusammen", b"beisammx"))  # of the same size
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

        assert _found(controller, "zusammen") == [run_id]
        assert _found(controller, "xxxx") == []


def test_misspellings_are_looked_up_among_the_words_of_every_recording(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        spoken = []
        for letter in "bcdefgh":
            run_id = transcribed_run(controller)
            _retranscribe(controller, run_id, f"Projekt{letter}a kommt bald")
            spoken.append(run_id)

        assert set(_found(controller, "projektxa")) == set(spoken)


def test_a_deleted_recording_takes_its_words_out_of_the_lookup(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        first = transcribed_run(controller)
        second = transcribed_run(controller)
        _retranscribe(controller, second, "Haushaltsplanung morgen")
        assert _found(controller, "haushaltsplanunk") == [second]

        controller.actions.delete_run(first)

        assert _found(controller, "haushaltsplanunk") == [second]
        assert _found(controller, "zusamen") == []


def test_a_recording_without_a_readable_transcript_has_no_text_in_its_place(
    tmp_path: Path,
) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        recorded_run(controller)
        unreadable = transcribed_run(controller)
        path = controller.runs.run_dir(unreadable) / TRANSCRIPT_TXT
        path.unlink()
        path.mkdir()

        assert _found(controller, "xx") == []


def test_a_misspelled_title_finds_a_recording_whose_transcript_is_no_text(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        controller.actions.set_title(run_id, "Haushaltsplanung")
        (controller.runs.run_dir(run_id) / TRANSCRIPT_TXT).write_bytes(b"\xff\xfe broken \x81")

        assert _found(controller, "haushaltsplanunk") == [run_id]
        assert _found(controller, "haushaltsplanunk") == [run_id]

        read = fakes_of(controller).store.switches.read
        assert read.count((run_id, TRANSCRIPT_TXT)) == 1


def test_a_transcript_that_cannot_be_read_now_is_read_at_the_next_search(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        controller.actions.set_title(run_id, "Haushaltsplanung")
        views = controller.runs.views()
        switches = fakes_of(controller).store.switches

        switches.read_error = PermissionError("another program holds it")
        titled = controller.search.find("haushaltsplanunk", views)
        spoken = controller.search.find("zusamen", views)
        switches.read_error = None

        assert ([hit.id for hit in titled], spoken) == ([run_id], [])
        assert [hit.id for hit in controller.search.find("zusamen", views)] == [run_id]


def test_a_recording_whose_details_cannot_be_read_is_found_by_its_name(tmp_path: Path) -> None:
    with running_controller(tmp_path, FakeClock()) as controller:
        run_id = transcribed_run(controller)
        corrupt(controller, run_id, "recording.json")

        assert _found(controller, run_id) == [run_id]
