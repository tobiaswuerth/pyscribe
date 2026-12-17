"""A job stopped after its speech was recognized keeps the words for the next run (issue #55)."""

from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_core import TRACK, one_track_info, stored_run
from jobs_harness import wait_idle

from pyscribe.domain.file_names import RECOGNITION_FILE
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.recognition import Recognitions, kept_words
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)
GERMAN = TranscriptionOptions(language="de", model="german-turbo")
HALLO = Word(start=0.0, end=1.0, text="Hallo")


def _state(store: RunStore, run_id: str) -> JobState:
    status = store.load_status(run_id)
    assert status is not None
    return status.state


def _transcribe(store: RunStore, run_id: str, target: str, options: TranscriptionOptions) -> None:
    manager = JobManager(store, now=lambda: NOW, clock=lambda: 0.0)
    engine = EngineHost(f"engine_targets:{target}")
    manager.start()
    with ExitStack() as stack:
        stack.callback(engine.close)
        stack.callback(manager.shutdown)
        manager.enqueue(run_id, options, LocalRunner(engine))
        wait_idle(manager)


def _said(store: RunStore, run_id: str) -> str:
    transcript = store.load_transcript(run_id)
    assert transcript is not None
    return transcript.utterances[0].text


def test_a_job_that_fails_after_recognizing_the_speech_keeps_the_words(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)

    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    assert _state(store, run_id) is JobState.FAILED
    kept = kept_words(store.folders.run_dir(run_id), one_track_info(run_id, NOW), GERMAN)
    assert kept == (HALLO,)


def test_the_next_run_with_the_same_model_and_language_uses_the_kept_words(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    _transcribe(store, run_id, "say_recognized", GERMAN)

    assert _said(store, run_id) == "Hallo"
    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


@pytest.mark.parametrize(
    "options",
    [
        TranscriptionOptions(language="de", model="swiss-german"),
        TranscriptionOptions(language="en", model="english-parakeet"),
    ],
)
def test_words_of_another_model_or_language_are_not_used(
    tmp_path: Path, options: TranscriptionOptions
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    _transcribe(store, run_id, "say_recognized", options)

    assert _said(store, run_id) == "nothing recognized before"


def test_damaged_kept_words_mean_a_full_transcription(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).write_text("{", encoding="utf-8")

    _transcribe(store, run_id, "say_recognized", GERMAN)

    assert _said(store, run_id) == "nothing recognized before"


def test_a_finished_transcription_leaves_no_kept_words(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    english = TranscriptionOptions(language="en", model="english-parakeet")
    Recognitions(store.folders).save(run_id, one_track_info(run_id, NOW), english, (HALLO,))

    _transcribe(store, run_id, "echo", GERMAN)

    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


def test_words_that_cannot_be_kept_do_not_stop_the_transcription(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).mkdir()

    _transcribe(store, run_id, "echo", GERMAN)

    assert _state(store, run_id) is JobState.DONE
    assert store.has_transcript(run_id)


def test_words_of_the_same_model_in_another_language_are_not_used(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    german = TranscriptionOptions(language="de", model="multilingual-large-v3")
    english = TranscriptionOptions(language="en", model="multilingual-large-v3")
    _transcribe(store, run_id, "recognize_then_fail", german)

    _transcribe(store, run_id, "say_recognized", english)

    assert _said(store, run_id) == "nothing recognized before"


def test_kept_words_with_times_that_are_no_numbers_mean_a_full_transcription(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    _transcribe(store, run_id, "recognize_then_fail", GERMAN)
    path = store.folders.run_dir(run_id) / RECOGNITION_FILE
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"start":0.0', '"start":NaN'), encoding="utf-8")

    _transcribe(store, run_id, "say_recognized", GERMAN)

    assert _state(store, run_id) is JobState.DONE
    assert _said(store, run_id) == "nothing recognized before"


def test_kept_words_of_audio_replaced_since_are_not_used(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    (store.folders.run_dir(run_id) / TRACK.file).write_bytes(b"another recording")
    _transcribe(store, run_id, "say_recognized", GERMAN)

    assert _said(store, run_id) == "nothing recognized before"


def test_words_that_cannot_be_stored_do_not_stop_the_transcription(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)

    _transcribe(store, run_id, "keep_unstorable_words", GERMAN)

    assert _state(store, run_id) is JobState.DONE
    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()
