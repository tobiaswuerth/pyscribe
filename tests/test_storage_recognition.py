"""The words a job recognized, kept in the run's folder until its transcript is saved."""

import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hang_guards import WAIT_S

from pyscribe.domain.cuts import Cut
from pyscribe.domain.file_names import RECOGNITION_FILE
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.storage.recognition import Recognitions, kept_words
from pyscribe.storage.runs import AudioFiles, RunStore

NOW = datetime(2026, 12, 11, 9, 30, tzinfo=UTC)
ENGLISH = TranscriptionOptions(language="en", model="english-parakeet")
WORDS = (Word(start=0.0, end=0.4, text="Hello"), Word(start=0.5, end=0.9, text="there"))
TRACK = TrackInfo(
    file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16000
)


def _run(root: Path) -> tuple[RunStore, str, RunInfo]:
    store = RunStore(root)
    run_id, path = store.folders.create(NOW)
    (path / TRACK.file).write_bytes(b"recorded sound")
    info = RunInfo(
        id=run_id, created=NOW, duration_s=1, state=RecordingState.COMPLETE, tracks=(TRACK,)
    )
    store.save_info(info)
    return store, run_id, info


def _kept(store: RunStore, run_id: str, info: RunInfo) -> tuple[Word, ...] | None:
    return kept_words(store.folders.run_dir(run_id), info, ENGLISH)


def test_kept_words_are_read_back_as_they_were_saved(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)

    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)

    assert _kept(store, run_id, info) == WORDS


def test_kept_words_written_with_a_byte_order_mark_are_read(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    recognitions = Recognitions(store.folders)
    recognitions.save(run_id, info, ENGLISH, WORDS)
    path = store.folders.run_dir(run_id) / RECOGNITION_FILE
    path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8-sig")

    assert _kept(store, run_id, info) == WORDS


def test_a_run_without_kept_words_has_none_and_says_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id, info = _run(tmp_path)

    with caplog.at_level(logging.DEBUG):
        found = _kept(store, run_id, info)

    assert found is None
    assert caplog.records == []


def test_forgotten_words_are_gone_and_forgetting_twice_is_harmless(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    recognitions = Recognitions(store.folders)
    recognitions.save(run_id, info, ENGLISH, WORDS)

    recognitions.forget(run_id)
    recognitions.forget(run_id)

    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


def test_words_of_audio_that_changed_since_are_not_used(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)

    (store.folders.run_dir(run_id) / TRACK.file).write_bytes(b"other sound, edited by hand")

    assert _kept(store, run_id, info) is None


def test_words_of_audio_of_another_size_but_the_same_time_are_not_used(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)
    track = store.folders.run_dir(run_id) / TRACK.file
    before = track.stat()

    track.write_bytes(b"other sound, its time kept by the editor")
    os.utime(track, ns=(before.st_atime_ns, before.st_mtime_ns))

    assert _kept(store, run_id, info) is None


def test_words_of_audio_rewritten_to_the_same_size_are_not_used(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)
    track = store.folders.run_dir(run_id) / TRACK.file
    before = track.stat()

    track.write_bytes(b"RECORDED SOUND")
    os.utime(track, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))

    assert _kept(store, run_id, info) is None


def test_words_of_audio_that_is_gone_are_not_used(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)

    (store.folders.run_dir(run_id) / TRACK.file).unlink()

    assert _kept(store, run_id, info) is None


def test_deleting_the_audio_deletes_the_kept_words(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)

    AudioFiles(store, read_wait_s=WAIT_S).delete(run_id)

    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


def _with_time(store: RunStore, run_id: str, info: RunInfo, stored: str, value: str) -> None:
    Recognitions(store.folders).save(run_id, info, ENGLISH, WORDS)
    path = store.folders.run_dir(run_id) / RECOGNITION_FILE
    text = path.read_text(encoding="utf-8")
    assert text.count(stored) == 1
    name = stored.split(":", maxsplit=1)[0]
    path.write_text(text.replace(stored, f"{name}:{value}"), encoding="utf-8")


@pytest.mark.parametrize("stored", ['"start":0.0', '"end":0.4'])
@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity"])
def test_words_with_times_that_are_no_numbers_are_passed_over_and_logged(
    tmp_path: Path, stored: str, value: str, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id, info = _run(tmp_path)
    _with_time(store, run_id, info, stored, value)

    with caplog.at_level(logging.WARNING):
        found = _kept(store, run_id, info)

    assert found is None
    assert RECOGNITION_FILE in caplog.text


@pytest.mark.parametrize("content", [b"{not json", b'{"model": "x"}', b"\xff\xfe\x00"])
def test_damaged_words_are_passed_over_and_logged(
    tmp_path: Path, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id, info = _run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).write_bytes(content)

    with caplog.at_level(logging.WARNING):
        found = _kept(store, run_id, info)

    assert found is None
    assert RECOGNITION_FILE in caplog.text


def test_words_that_cannot_be_read_are_passed_over_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id, info = _run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).mkdir()

    with caplog.at_level(logging.WARNING):
        found = _kept(store, run_id, info)

    assert found is None
    assert RECOGNITION_FILE in caplog.text


def test_words_recognized_before_the_cuts_changed_are_not_used(tmp_path: Path) -> None:
    store, run_id, info = _run(tmp_path)
    cut = info.model_copy(update={"cuts": (Cut(start_s=0.25, end_s=0.75),)})
    Recognitions(store.folders).save(run_id, cut, ENGLISH, [Word(start=0, end=0.2, text="Hi")])

    assert _kept(store, run_id, cut) == (Word(start=0, end=0.2, text="Hi"),)
    assert _kept(store, run_id, info) is None
