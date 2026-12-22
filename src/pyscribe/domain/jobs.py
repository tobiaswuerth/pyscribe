import math
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.formats import STORED, StoredTime, storable
from pyscribe.domain.transcript import Transcript, speaker_count, word_count


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TranscriptCounts(BaseModel):
    """So a list of runs need not read the saved transcript."""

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
    finished_at: StoredTime | None = None
    remote_job: str | None = None
    """Written by the app so that the next start can clean up after a crash."""
    counts: TranscriptCounts | None = None
    """Of the run's saved transcript, which decides: a status without them is counted from it."""
    stage_progress: float | None = None
    """How far the stage itself is, where it can tell; `progress` is the whole job's."""
    remaining_s: float | None = None
    """The stage's time left at its pace so far, once that says something."""

    def with_progress(
        self,
        stage: str,
        fraction: float,
        *,
        stage_fraction: float | None = None,
        remaining_s: float | None = None,
    ) -> "JobStatus":
        update = {
            "stage": stage,
            "progress": _fraction(fraction) or 0.0,
            "stage_progress": _fraction(stage_fraction),
            "remaining_s": remaining_s
            if remaining_s is not None and 0 <= remaining_s < math.inf
            else None,
        }
        return self.model_copy(update=update)

    def counting(self, transcript: Transcript) -> "JobStatus":
        counts = TranscriptCounts(words=word_count(transcript), speakers=speaker_count(transcript))
        return self.model_copy(update={"counts": counts})


STARTING = "Starting"
"""The stage of a job before its engine reports one: starting up, loading libraries."""


def _fraction(value: float | None) -> float | None:
    if value is None or math.isnan(value):
        return None
    return min(max(value, 0.0), 1.0)


def transition(
    status: JobStatus, target: JobState, *, at: datetime, error: str | None = None
) -> JobStatus:
    if target not in _ALLOWED[status.state]:
        msg = f"A {status.state} job cannot become {target}."
        raise InvalidTransitionError(msg)
    update: dict[str, object] = {
        "state": target,
        "error": None if error is None else storable(error),
        "stage_progress": None,
        "remaining_s": None,
    }
    if target is JobState.QUEUED:
        update |= {"stage": "", "progress": 0.0, "started_at": None, "finished_at": None}
    elif target is JobState.RUNNING:
        update |= {"started_at": at, "stage": STARTING}
    else:
        update["finished_at"] = at
        if target is JobState.DONE:
            update |= {"progress": 1.0, "stage": "Done"}
    return status.model_copy(update=update)


RESTARTED_BY_APP = "PyScribe was closed before this job finished. Start it again."


def recover_after_restart(
    status: JobStatus, *, at: datetime, message: str = RESTARTED_BY_APP
) -> JobStatus:
    # A job left queued or running when its process exited can never finish.
    if status.state in FINISHED:
        return status
    return status.model_copy(
        update={
            "state": JobState.FAILED,
            "finished_at": at,
            "error": message,
            "stage_progress": None,
            "remaining_s": None,
        }
    )
