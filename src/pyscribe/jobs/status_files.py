"""The status each run keeps in its transcription.json, as the job queue writes and reads it.

A write that fails must not fail the job; a status read back after a restart may describe a job
that a crash ended, which is worked out here.
"""

import logging
from collections.abc import Callable
from datetime import datetime

from pydantic import ValidationError

from pyscribe.domain.jobs import JobState, JobStatus, recover_after_restart, transition
from pyscribe.storage.runs import STATUS_FILE, TRANSCRIPT_JSON, RunStore, RunStoreError

_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)
logger = logging.getLogger(__name__)


def save_quietly(store: RunStore, run_id: str, status: JobStatus, what: str) -> None:
    """Save a status if possible.

    A file held by a virus scanner or sync client is not worth failing hours of work (or the
    start of the app) over: the in-memory status is what counts.
    """
    try:
        store.save_status(run_id, status)
    except (OSError, RunStoreError):
        logger.warning("Could not save %s of %s", what, run_id, exc_info=True)


class StatusRecovery:
    """Reads the statuses an earlier process saved as what they really came to."""

    def __init__(self, store: RunStore, now: Callable[[], datetime], restart_message: str) -> None:
        self._store = store
        self._now = now
        self._restart_message = restart_message

    def load(self, run_id: str) -> JobStatus | None:
        """Return the run's status now; None if it was never transcribed.

        A job that a crash left unfinished is failed (or done, if its transcript was saved), and
        the change is saved; a damaged status file fails the run.
        """
        try:
            status = self._store.load_status(run_id)
        except _UNREADABLE as error:
            return self._unreadable(error)
        if status is None:
            return None
        recovered = self._counted(run_id, self._recover(run_id, status))
        if recovered != status:
            save_quietly(self._store, run_id, recovered, "the recovered status")
        return recovered

    def _recover(self, run_id: str, status: JobStatus) -> JobStatus:
        """Work out what a status left by an earlier process really was.

        A job whose transcript was saved did finish; only the write of its final status failed. The
        transcript names the job that made it, because a file's time is only as good as the clock
        of the disk it sits on.
        """
        if status.state is JobState.RUNNING and self._transcript_is_from(run_id, status.started_at):
            return transition(status, JobState.DONE, at=self._now())
        return recover_after_restart(status, at=self._now(), message=self._restart_message)

    def _transcript_is_from(self, run_id: str, started_at: datetime | None) -> bool:
        try:
            saved = self._store.load_transcript(run_id)
        except _UNREADABLE:
            return False  # a damaged transcript is no proof that the job finished
        return saved is not None and started_at is not None and saved.job_started_at == started_at

    def _counted(self, run_id: str, status: JobStatus) -> JobStatus:
        """Count the transcript of a status that a PyScribe before 2.2 wrote without counts."""
        if status.counts is not None:
            return status
        try:
            saved = self._store.load_transcript(run_id)
        except _UNREADABLE as error:
            folder = self._store.folders.run_dir(run_id)
            logger.warning("Cannot count the words of %s in %s: %s", TRANSCRIPT_JSON, folder, error)
            return status
        return status if saved is None else status.counting(saved)

    def _unreadable(self, error: Exception) -> JobStatus:
        """Shown for a run whose status file is damaged; transcribing again replaces the file."""
        message = f"{STATUS_FILE} cannot be read ({error}). Transcribe again to replace it."
        return JobStatus(state=JobState.FAILED, error=message, finished_at=self._now())
