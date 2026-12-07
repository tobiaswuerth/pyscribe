"""Transcription job states and the transitions between them."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.formats import STORED
from pyscribe.domain.transcript import Transcript, speaker_count, word_count


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TranscriptCounts(BaseModel):
    """Words and speakers of a run's saved transcript, so a list of runs need not read it."""

    model_config = STORED

    words: int
    speakers: int


FINISHED = frozenset({JobState.DONE, JobState.FAILED, JobState.CANCELLED})

_ALLOWED: dict[JobState, frozenset[JobState]] = {
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.CANCELLED}),
    JobState.RUNNING: frozenset({JobState.DONE, JobState.FAILED, JobState.CANCELLED}),
    JobState.DONE: frozenset({JobState.QUEUED}),
    JobState.FAILED: frozenset({JobState.QUEUED}),
    JobState.CANCELLED: frozenset({JobState.QUEUED}),
}


class JobStatus(BaseModel):
    model_config = STORED

    state: JobState
    stage: str = ""
    progress: float = 0.0
    error: str | None = None
    model: str | None = None
    backend: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    remote_job: str | None = None
    """Where the job runs on a remote worker while it has not been deleted there; written by the
    app so that the next start can clean up after a crash."""
    counts: TranscriptCounts | None = None
    """Of the run's saved transcript, which decides: a status without them is counted from it."""

    def with_progress(self, stage: str, fraction: float) -> "JobStatus":
        return self.model_copy(update={"stage": stage, "progress": min(max(fraction, 0.0), 1.0)})

    def counting(self, transcript: Transcript) -> "JobStatus":
        """Take the counts of a newly saved transcript."""
        counts = TranscriptCounts(words=word_count(transcript), speakers=speaker_count(transcript))
        return self.model_copy(update={"counts": counts})


def transition(
    status: JobStatus, target: JobState, *, at: datetime, error: str | None = None
) -> JobStatus:
    if target not in _ALLOWED[status.state]:
        msg = f"A {status.state} job cannot become {target}."
        raise InvalidTransitionError(msg)
    update: dict[str, Any] = {"state": target, "error": error}
    if target is JobState.QUEUED:
        update |= {"stage": "", "progress": 0.0, "started_at": None, "finished_at": None}
    elif target is JobState.RUNNING:
        update |= {"started_at": at, "stage": "Starting"}
    else:
        update["finished_at"] = at
        if target is JobState.DONE:
            update |= {"progress": 1.0, "stage": "Done"}
    return status.model_copy(update=update)


RESTARTED_BY_APP = "PyScribe was closed before this job finished. Start it again."


def recover_after_restart(
    status: JobStatus, *, at: datetime, message: str = RESTARTED_BY_APP
) -> JobStatus:
    """Fail a job left queued or running when its process exited; it can never finish."""
    if status.state in FINISHED:
        return status
    return status.model_copy(
        update={
            "state": JobState.FAILED,
            "finished_at": at,
            "error": message,
        }
    )
