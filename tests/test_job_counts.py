"""The words and speakers of a run's transcript, kept in its status so a list need not read it."""

from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fake_core import PlayingRunner, started_manager, stored_run
from fakes import FakeClock
from hang_guards import WAIT_S

from pyscribe.domain.file_names import TRANSCRIPT_JSON
from pyscribe.domain.jobs import JobState, JobStatus, TranscriptCounts
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed
from pyscribe.jobs.manager import JobManager
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)


def _transcript(*lines: tuple[str, str]) -> Transcript:
    return Transcript(
        utterances=tuple(
            Utterance(start=i, end=i + 1, speaker=speaker, text=text)
            for i, (speaker, text) in enumerate(lines)
        ),
        model="german-turbo",
        language="de",
    )


THREE_LINES = _transcript(
    ("Speaker 1", "Guten Morgen zusammen."),
    ("Speaker 2", "Hallo."),
    ("Speaker 1", "Los geht's mit dem neuen Plan."),
)


def _transcribe(manager: JobManager, run_id: str, *events: EngineEvent) -> JobStatus:
    def play(request: EngineRequest) -> list[EngineEvent]:
        del request
        return list(events)

    manager.enqueue(run_id, TranscriptionOptions(), PlayingRunner(play))
    assert manager.watch.wait_finished(run_id, WAIT_S)
    status = manager.watch.status(run_id)
    assert status is not None
    return status


def test_a_finished_job_keeps_the_words_and_speakers_of_its_transcript(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    try:
        status = _transcribe(manager, run_id, Done(THREE_LINES))
    finally:
        manager.shutdown()

    assert (status.state, status.counts) == (JobState.DONE, TranscriptCounts(words=10, speakers=2))
    assert store.load_status(run_id) == status


def test_the_counts_describe_the_saved_transcript_until_another_one_replaces_it(
    tmp_path: Path,
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    manager = started_manager(store, NOW)
    try:
        _transcribe(manager, run_id, Done(THREE_LINES))
        failed = _transcribe(manager, run_id, Failed("Graphics card too hot"))
        again = _transcribe(manager, run_id, Done(_transcript(("Speaker 1", "Kurz."))))
    finally:
        manager.shutdown()

    assert (failed.state, failed.counts) == (
        JobState.FAILED,
        TranscriptCounts(words=10, speakers=2),
    )
    assert again.counts == TranscriptCounts(words=1, speakers=1)


def _done_before_counts(tmp_path: Path) -> tuple[RunStore, str]:
    """Store a run as a PyScribe before 2.2 transcribed it: no counts in its status."""
    store, run_id = stored_run(tmp_path, NOW)
    store.save_transcript(run_id, THREE_LINES)
    store.save_status(run_id, JobStatus(state=JobState.DONE, progress=1.0, finished_at=NOW))
    return store, run_id


class _CountingStore(RunStore):
    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.transcripts_read = 0

    @override
    def load_transcript(self, run_id: str) -> Transcript | None:
        self.transcripts_read += 1
        return super().load_transcript(run_id)


def test_a_status_written_before_the_counts_gets_them_from_its_transcript_once(
    tmp_path: Path,
) -> None:
    _, run_id = _done_before_counts(tmp_path)
    store = _CountingStore(tmp_path)

    JobManager(store, now=lambda: NOW, clock=FakeClock().now).load_existing()
    status = store.load_status(run_id)
    read_first = store.transcripts_read
    JobManager(store, now=lambda: NOW, clock=FakeClock().now).load_existing()

    assert status is not None
    assert (status.state, status.counts) == (JobState.DONE, TranscriptCounts(words=10, speakers=2))
    assert read_first == 1
    assert store.transcripts_read == read_first


def test_a_run_that_was_never_transcribed_has_no_counts(tmp_path: Path) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.save_status(run_id, JobStatus(state=JobState.FAILED, error="No worker", finished_at=NOW))
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    manager.load_existing()

    status = manager.watch.status(run_id)
    assert status is not None
    assert status.counts is None


def test_a_transcript_that_cannot_be_read_leaves_the_counts_unknown(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = _done_before_counts(tmp_path)
    (store.folders.run_dir(run_id) / TRANSCRIPT_JSON).write_text("{broken", encoding="utf-8")
    manager = JobManager(store, now=lambda: NOW, clock=FakeClock().now)

    manager.load_existing()

    status = manager.watch.status(run_id)
    assert status is not None
    assert (status.state, status.counts) == (JobState.DONE, None)
    assert TRANSCRIPT_JSON in caplog.text
