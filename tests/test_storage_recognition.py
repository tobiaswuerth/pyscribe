"""The words a job recognized, kept in the run's folder until its transcript is saved."""

import logging
from datetime import UTC, datetime
from pathlib import Path

import pytest

from pyscribe.domain.transcript import Recognition, Word
from pyscribe.storage.recognition import RECOGNITION_FILE, Recognitions, read_recognition
from pyscribe.storage.runs import RunStore

RECOGNIZED = Recognition(
    model="english-parakeet", language="en", words=(Word(start=0.0, end=0.4, text="Hello"),)
)


def _run(root: Path) -> tuple[RunStore, str]:
    store = RunStore(root)
    run_id, _ = store.folders.create(datetime(2026, 12, 11, 9, 30, tzinfo=UTC))
    return store, run_id


def test_recognized_words_are_read_back_as_they_were_saved(tmp_path: Path) -> None:
    store, run_id = _run(tmp_path)

    Recognitions(store.folders).save(run_id, RECOGNIZED)

    assert read_recognition(store.folders.run_dir(run_id)) == RECOGNIZED


def test_a_run_without_recognized_words_has_none_and_says_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = _run(tmp_path)

    with caplog.at_level(logging.DEBUG):
        found = read_recognition(store.folders.run_dir(run_id))

    assert found is None
    assert caplog.records == []


def test_forgotten_words_are_gone_and_forgetting_twice_is_harmless(tmp_path: Path) -> None:
    store, run_id = _run(tmp_path)
    recognitions = Recognitions(store.folders)
    recognitions.save(run_id, RECOGNIZED)

    recognitions.forget(run_id)
    recognitions.forget(run_id)

    assert not (store.folders.run_dir(run_id) / RECOGNITION_FILE).exists()


@pytest.mark.parametrize("content", [b"{not json", b'{"model": "x"}', b"\xff\xfe\x00"])
def test_damaged_words_are_passed_over_and_logged(
    tmp_path: Path, content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = _run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).write_bytes(content)

    with caplog.at_level(logging.WARNING):
        found = read_recognition(store.folders.run_dir(run_id))

    assert found is None
    assert RECOGNITION_FILE in caplog.text


def test_words_that_cannot_be_read_are_passed_over_and_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = _run(tmp_path)
    (store.folders.run_dir(run_id) / RECOGNITION_FILE).mkdir()

    with caplog.at_level(logging.WARNING):
        found = read_recognition(store.folders.run_dir(run_id))

    assert found is None
    assert RECOGNITION_FILE in caplog.text
