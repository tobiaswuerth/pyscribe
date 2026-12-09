"""The thread of the job queue: it runs the queued jobs one at a time, each to its end."""

import logging
from collections.abc import Callable
from datetime import datetime
from time import monotonic

from pyscribe.domain.errors import describe
from pyscribe.domain.jobs import JobState, transition
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress
from pyscribe.jobs.orphans import Orphans
from pyscribe.jobs.runners import CancelSignal, Runner, RunningJob
from pyscribe.jobs.status_files import save_quietly
from pyscribe.jobs.table import JobTable
from pyscribe.storage.runs import RunStore

POLL_S = 0.2
SAVE_PROGRESS_EVERY_S = 1.0
IDLE_WAKE_S = 5.0
"""How often the idle queue thread looks up; a new job or shutdown wakes it at once."""
logger = logging.getLogger(__name__)


class JobLoop:
    """Takes the queued jobs one at a time and follows each until it ends.

    Whatever goes wrong with a job fails that job only: the loop serves the queue until shutdown.
    """

    def __init__(self, table: JobTable, store: RunStore, now: Callable[[], datetime]) -> None:
        self._table = table
        self._store = store
        self._now = now
        self._orphans = Orphans(table, store)

    def run(self) -> None:
        """Serve the queue until the job manager shuts down: the body of its thread."""
        table = self._table
        while True:
            with table.lock:
                while not table.queue and not table.stopping:
                    table.lock.wait(IDLE_WAKE_S)
                if table.stopping:
                    return
                # Leaving the queue and becoming RUNNING is one step, so `cancel` never sees a
                # job that is QUEUED but no longer in the queue.
                run_id = table.queue.popleft()
                options, runner = table.pending.pop(run_id)
                table.running = run_id
                cancel = table.cancels[run_id] = CancelSignal()
                status = transition(table.statuses[run_id], JobState.RUNNING, at=self._now())
                table.statuses[run_id] = status.model_copy(update={"backend": runner.name})
            try:
                self._run(run_id, options, runner, cancel)
            except Exception:
                # Even saving the failure can fail (disk full); keep serving the queue regardless.
                logger.exception("Could not record the outcome of %s", run_id)
            finally:
                with table.lock:
                    table.running = None
                    del table.cancels[run_id]
                    table.lock.notify_all()

    def _run(
        self, run_id: str, options: TranscriptionOptions, runner: Runner, cancel: CancelSignal
    ) -> None:
        """Run one job. Whatever goes wrong fails this job only; the queue thread must survive."""
        job: RunningJob | None = None
        with self._table.lock:
            running = self._table.statuses[run_id]
        try:
            self._store.save_status(run_id, running)
            self._orphans.release(runner, cancel)
            job = runner.start(
                self._store.folders.run_dir(run_id), self._store.load_info(run_id), options, cancel
            )
            self._orphans.remember(run_id, job)
            self._follow(run_id, job, cancel)
        except Exception as error:
            aborted = cancel.is_set()
            level = logging.INFO if aborted else logging.ERROR
            logger.log(level, "Transcription of %s ended early", run_id, exc_info=True)
            if job is not None and not job.finished:
                try:
                    job.cancel()
                except Exception:
                    # The job's own failure is what the user needs to see, not this one.
                    logger.exception("Could not stop the failed job of %s", run_id)
            if aborted:
                self._finish(run_id, JobState.CANCELLED, job=job)
            else:
                self._finish(run_id, JobState.FAILED, describe(error), job)

    def _follow(self, run_id: str, job: RunningJob, cancel: CancelSignal) -> None:
        last_save = 0.0
        while True:
            if cancel.is_set():
                job.cancel()
                self._finish(run_id, JobState.CANCELLED, job=job)
                return
            event = job.poll(POLL_S)
            if isinstance(event, Progress):
                with self._table.lock:
                    status = self._table.statuses[run_id].with_progress(event.stage, event.fraction)
                    self._table.statuses[run_id] = status
                if monotonic() - last_save >= SAVE_PROGRESS_EVERY_S:
                    last_save = monotonic()
                    save_quietly(self._store, run_id, status, "the progress")
            elif isinstance(event, Done):
                started_at = self._table.statuses[run_id].started_at
                saved = event.transcript.model_copy(update={"job_started_at": started_at})
                self._store.save_transcript(run_id, saved)
                self._acknowledge(run_id, job)
                self._finish(run_id, JobState.DONE, job=job, saved=saved)
                return
            elif isinstance(event, Failed):
                self._finish(run_id, JobState.FAILED, event.error, job)
                return

    def _acknowledge(self, run_id: str, job: RunningJob) -> None:
        """Tell the backend the transcript is safe here. The result is saved: this may fail."""
        try:
            job.acknowledge()
        except Exception:
            logger.warning("Could not delete the finished job of %s", run_id, exc_info=True)

    def _finish(
        self,
        run_id: str,
        state: JobState,
        error: str | None = None,
        job: RunningJob | None = None,
        saved: Transcript | None = None,
    ) -> None:
        """End the job; `saved` is the transcript it saved, whose counts the status keeps."""
        with self._table.lock:
            status = transition(self._table.statuses[run_id], state, at=self._now(), error=error)
            if saved is not None:
                status = status.counting(saved)
            if job is not None:
                left_behind = self._orphans.left_behind(run_id, job)
                status = status.model_copy(update={"remote_job": left_behind})
        # Saved before anyone waiting for the end can see it, so that they may delete the run.
        # Not under the lock: a slow disk must not stop everybody who reads a status.
        try:
            save_quietly(self._store, run_id, status, "the status")
        finally:
            # Whatever went wrong, this process must not show a dead job running.
            with self._table.lock:
                self._table.statuses[run_id] = status
