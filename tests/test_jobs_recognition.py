"""A job stopped after its speech was recognized keeps the words for the next run (issue #55)."""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from jobs_harness import wait_idle

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Recognition, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.recognition import RECOGNITION_FILE, Recognitions, read_recognition
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 12, 11, 12, tzinfo=UTC)
GERMAN = TranscriptionOptions(language="de", model="german-turbo")
HALLO = Word(start=0.0, end=1.0, text="Hallo")
TRACK = TrackInfo(
    file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
)


def _store_with_run(tmp_path: Path) -> tuple[RunStore, str]:
    store = RunStore(tmp_path)
    run_id, path = store.folders.create(NOW)
    (path / TRACK.file).write_bytes(b"")
    info = RunInfo(
        id=run_id, created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(TRACK,)
    )
    store.save_info(info)
    return store, run_id


def _transcribe(store: RunStore, run_id: str, target: str, options: TranscriptionOptions) -> None:
    manager = JobManager(store, now=lambda: NOW, clock=lambda: 0.0)
    manager.start()
    try:
        manager.enqueue(run_id, options, LocalRunner(f"engine_targets:{target}"))
        assert wait_idle(manager)
    finally:
        manager.shutdown()


def _said(store: RunStore, run_id: str) -> str:
    transcript = store.load_transcript(run_id)
    assert transcript is not None
    return transcript.utterances[0].text


def test_a_job_that_fails_after_recognizing_the_speech_keeps_the_words(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)

    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    status = store.load_status(run_id)
    assert status is not None
    assert status.state is JobState.FAILED
    kept = read_recognition(store.folders.run_dir(run_id))
    assert kept == Recognition(model="german-turbo", language="de", words=(HALLO,))


def test_the_next_run_with_the_same_model_and_language_uses_the_kept_words(
    tmp_path: Path,
) -> None:
    store, run_id = _store_with_run(tmp_path)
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
    store, run_id = _store_with_run(tmp_path)
    _transcribe(store, run_id, "recognize_then_fail", GERMAN)

    _transcribe(store, run_id, "say_recognized", options)

    assert _said(store, run_id) == "nothing recognized before"


def test_damaged_kept_words_mean_a_full_transcription(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).write_text("{", encoding="utf-8")

    _transcribe(store, run_id, "say_recognized", GERMAN)

    assert _said(store, run_id) == "nothing recognized before"


def test_a_finished_transcription_leaves_no_kept_words(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    Recognitions(store.folders).save(
        run_id, Recognition(model="english-parakeet", language="en", words=(HALLO,))
    )

    _transcribe(store, run_id, "echo", GERMAN)

    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


def test_words_that_cannot_be_kept_do_not_stop_the_transcription(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).mkdir()

    _transcribe(store, run_id, "echo", GERMAN)

    status = store.load_status(run_id)
    assert status is not None
    assert status.state is JobState.DONE
    assert store.has_transcript(run_id)


def test_words_of_the_same_model_in_another_language_are_not_used(tmp_path: Path) -> None:
    store, run_id = _store_with_run(tmp_path)
    german = TranscriptionOptions(language="de", model="multilingual-large-v3")
    english = TranscriptionOptions(language="en", model="multilingual-large-v3")
    _transcribe(store, run_id, "recognize_then_fail", german)

    _transcribe(store, run_id, "say_recognized", english)

    assert _said(store, run_id) == "nothing recognized before"
