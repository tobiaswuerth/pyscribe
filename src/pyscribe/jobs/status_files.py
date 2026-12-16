import logging
from collections.abc import Callable
from datetime import datetime

from pydantic import ValidationError

from pyscribe.domain.file_names import STATUS_FILE, TRANSCRIPT_JSON
from pyscribe.domain.jobs import JobState, JobStatus, recover_after_restart, transition
from pyscribe.storage.runs import RunStore, RunStoreError

_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)
logger = logging.getLogger(__name__)


def quietly[*A](what: str, run_id: str, action: Callable[[str, *A], None], *args: *A) -> None:
    # A file that only keeps work in memory safe, held by a virus scanner or sync client, is not
    # worth failing hours of work (or the start of the app) over.
    try:
        action(run_id, *args)
    except (OSError, RunStoreError, ValidationError):
        logger.warning("Could not %s of %s", what, run_id, exc_info=True)


def save_quietly(store: RunStore, run_id: str, status: JobStatus, what: str) -> None:
    quietly(f"save {what}", run_id, store.save_status, status)


class StatusRecovery:
    def __init__(self, store: RunStore, now: Callable[[], datetime], restart_message: str) -> None:
        self._store = store
        self._now = now
        self._restart_message = restart_message

    def load(self, run_id: str) -> JobStatus | None:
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
        # The transcript names the job that made it, because a file's time is only as good as
        # the clock of the disk it sits on.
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
        message = f"{STATUS_FILE} cannot be read ({error}). Transcribe again to replace it."
        return JobStatus(state=JobState.FAILED, error=message)
