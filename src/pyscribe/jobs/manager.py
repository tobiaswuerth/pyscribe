"""The job queue. One background thread runs jobs one at a time (GPU memory is the limit).

Statuses live in memory for the UI and are persisted to each run's transcription.json, so they
survive restarts; jobs that were unfinished at exit are marked failed on the next start (or done,
if their transcript had been saved). A job that runs on a remote worker is recorded with the run,
so the next remote job can delete what a crash left on the worker.
"""

import logging
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from time import monotonic

from pydantic import ValidationError

from pyscribe.domain.errors import InvalidTransitionError, describe
from pyscribe.domain.jobs import (
    FINISHED,
    RESTARTED_BY_APP,
    JobState,
    JobStatus,
    recover_after_restart,
    transition,
)
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress
from pyscribe.jobs.runners import CancelSignal, Runner, RunningJob
from pyscribe.storage.runs import STATUS_FILE, TRANSCRIPT_JSON, RunStore, RunStoreError

POLL_S = 0.2
SAVE_PROGRESS_EVERY_S = 1.0
_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)
logger = logging.getLogger(__name__)


class JobManager:
    def __init__(
        self,
        store: RunStore,
        *,
        now: Callable[[], datetime],
        restart_message: str = RESTARTED_BY_APP,
    ) -> None:
        self._store = store
        self._now = now
        self._restart_message = restart_message
        self._lock = threading.Condition()
        self._statuses: dict[str, JobStatus] = {}
        self._pending: dict[str, tuple[TranscriptionOptions, Runner]] = {}
        self._queue: deque[str] = deque()
        self._cancels: dict[str, CancelSignal] = {}
        """The abort signal of the running job."""
        self._orphans: dict[str, str] = {}
        """Jobs left on a worker (by a crash or an outage): address -> run id."""
        self._queueing: set[str] = set()
        """Runs whose first status is being written by `enqueue`."""
        self._running: str | None = None
        self._stopping = False
        self._thread: threading.Thread | None = None

    @property
    def busy(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._running is not None

    def load_existing(self) -> None:
        """Read persisted statuses of all runs and fail the ones left unfinished by a crash.

        Also used after the save folder changed; only allowed while no job is queued or running.
        """
        with self._lock:
            if self._queue or self._running is not None:
                msg = "Wait for the running transcriptions to finish or abort them first."
                raise InvalidTransitionError(msg)
            self._statuses.clear()
            self._orphans.clear()
        for entry in self._store.list_runs():
            try:
                status = self._store.load_status(entry.id)
            except _UNREADABLE as error:
                with self._lock:
                    self._statuses[entry.id] = self._unreadable(error)
                continue
            if status is None:
                continue
            recovered = self._counted(entry.id, self._recover(entry.id, status))
            if recovered != status:
                self._save_quietly(entry.id, recovered, "the recovered status")
            with self._lock:
                self._statuses[entry.id] = recovered
                if recovered.remote_job is not None:
                    self._orphans[recovered.remote_job] = entry.id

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
            folder = self._store.run_dir(run_id)
            logger.warning("Cannot count the words of %s in %s: %s", TRANSCRIPT_JSON, folder, error)
            return status
        return status if saved is None else status.counting(saved)

    def _unreadable(self, error: Exception) -> JobStatus:
        """Shown for a run whose status file is damaged; transcribing again replaces the file."""
        message = f"{STATUS_FILE} cannot be read ({error}). Transcribe again to replace it."
        return JobStatus(state=JobState.FAILED, error=message, finished_at=self._now())

    def start(self) -> None:
        self._thread = threading.Thread(target=self._work, name="jobs", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._stopping = True
            running = self._cancels[self._running] if self._running is not None else None
            self._lock.notify_all()
        if running is not None:
            running.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def status(self, run_id: str) -> JobStatus | None:
        with self._lock:
            return self._statuses.get(run_id)

    def statuses(self) -> dict[str, JobStatus]:
        with self._lock:
            return dict(self._statuses)

    def enqueue(self, run_id: str, options: TranscriptionOptions, runner: Runner) -> None:
        """Queue a run to be transcribed with these options on this runner."""
        with self._lock:
            current = self._statuses.get(run_id, JobStatus(state=JobState.DONE))
            if current.state not in FINISHED or run_id in self._queueing:
                msg = f"Run {run_id} is already {current.state}."
                raise InvalidTransitionError(msg)
            status = transition(current, JobState.QUEUED, at=self._now())
            status = status.model_copy(update={"model": options.model})
            self._queueing.add(run_id)
        try:
            self._store.save_status(run_id, status)  # first, so a failed write changes nothing
        except BaseException:
            with self._lock:
                self._queueing.discard(run_id)
            raise
        with self._lock:
            self._queueing.discard(run_id)
            if current.remote_job is not None:
                self._orphans[current.remote_job] = run_id
            self._statuses[run_id] = status
            self._pending[run_id] = (options, runner)
            self._queue.append(run_id)
            self._lock.notify_all()

    def cancel(self, run_id: str) -> None:
        with self._lock:
            status = self._statuses.get(run_id)
            if status is None or status.state in FINISHED:
                return
            if run_id in self._pending:
                self._queue.remove(run_id)
                del self._pending[run_id]
                cancelled = transition(status, JobState.CANCELLED, at=self._now())
                self._statuses[run_id] = cancelled
                self._lock.notify_all()
            else:
                cancelled = None
                signal = self._cancels[run_id]
        if cancelled is not None:
            self._save_quietly(run_id, cancelled, "the cancelled status")
        else:
            signal.set()  # outside the lock: it interrupts whatever the runner is waiting for

    def wait_finished(self, run_id: str, timeout: float) -> bool:
        def unfinished() -> bool:
            status = self._statuses.get(run_id)
            return status is not None and status.state not in FINISHED

        return self._wait_while(unfinished, timeout)

    def forget(self, run_id: str) -> None:
        """Drop a finished job from memory (its run folder is about to be deleted)."""
        with self._lock:
            current = self._statuses.get(run_id)
            if current is not None and current.state not in FINISHED:
                msg = f"Cannot forget run {run_id} while it is {current.state}."
                raise InvalidTransitionError(msg)
            self._statuses.pop(run_id, None)

    def wait_idle(self, timeout: float) -> bool:
        """Block until no job is queued or running (for tests and scripted use)."""
        return self._wait_while(lambda: bool(self._queue) or self._running is not None, timeout)

    def _wait_while(self, waiting: Callable[[], bool], timeout: float) -> bool:
        """Wait up to `timeout` seconds for `waiting` (read under the lock) to turn False."""
        end = monotonic() + timeout
        with self._lock:
            while waiting():
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self._lock.wait(remaining)
        return True

    def _work(self) -> None:
        while True:
            with self._lock:
                while not self._queue and not self._stopping:
                    self._lock.wait()
                if self._stopping:
                    return
                # Leaving the queue and becoming RUNNING is one step, so `cancel` never sees a
                # job that is QUEUED but no longer in the queue.
                run_id = self._queue.popleft()
                options, runner = self._pending.pop(run_id)
                self._running = run_id
                cancel = self._cancels[run_id] = CancelSignal()
                status = transition(self._statuses[run_id], JobState.RUNNING, at=self._now())
                self._statuses[run_id] = status.model_copy(update={"backend": runner.name})
            try:
                self._run(run_id, options, runner, cancel)
            except Exception:
                # Even saving the failure can fail (disk full); keep serving the queue regardless.
                logger.exception("Could not record the outcome of %s", run_id)
            finally:
                with self._lock:
                    self._running = None
                    del self._cancels[run_id]
                    self._lock.notify_all()

    def _run(
        self, run_id: str, options: TranscriptionOptions, runner: Runner, cancel: CancelSignal
    ) -> None:
        """Run one job. Whatever goes wrong fails this job only; the queue thread must survive."""
        job: RunningJob | None = None
        with self._lock:
            running = self._statuses[run_id]
        try:
            self._store.save_status(run_id, running)
            self._release_orphans(runner, cancel)
            job = runner.start(
                self._store.run_dir(run_id), self._store.load_info(run_id), options, cancel
            )
            self._remember_reference(run_id, job)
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

    def _release_orphans(self, runner: Runner, cancel: CancelSignal) -> None:
        """Delete the jobs a crash left on the backend, if this runner is the one that owns them."""
        with self._lock:
            orphans = dict(self._orphans)
        for reference, run_id in orphans.items():
            if cancel.is_set():
                return
            try:
                released = runner.release(reference)
            except Exception:
                logger.warning("Could not release the job %s", reference, exc_info=True)
                continue
            if released:
                self._forget_orphan(run_id, reference)

    def _forget_orphan(self, run_id: str, reference: str) -> None:
        with self._lock:
            self._orphans.pop(reference, None)
            status = self._statuses.get(run_id)
            if status is None or status.remote_job != reference:
                return
            status = status.model_copy(update={"remote_job": None})
            self._statuses[run_id] = status
        self._save_quietly(run_id, status, "the status without the released job")

    def _remember_reference(self, run_id: str, job: RunningJob) -> None:
        """Record where a remote job runs, so that a crash cannot leave it behind unnoticed."""
        reference = job.reference
        if reference is None:
            return
        with self._lock:
            status = self._statuses[run_id].model_copy(update={"remote_job": reference})
            self._statuses[run_id] = status
        self._save_quietly(run_id, status, "where the job runs")

    def _follow(self, run_id: str, job: RunningJob, cancel: CancelSignal) -> None:
        last_save = 0.0
        while True:
            if cancel.is_set():
                job.cancel()
                self._finish(run_id, JobState.CANCELLED, job=job)
                return
            event = job.poll(POLL_S)
            if isinstance(event, Progress):
                with self._lock:
                    status = self._statuses[run_id].with_progress(event.stage, event.fraction)
                    self._statuses[run_id] = status
                if monotonic() - last_save >= SAVE_PROGRESS_EVERY_S:
                    last_save = monotonic()
                    self._save_quietly(run_id, status, "the progress")
            elif isinstance(event, Done):
                started_at = self._statuses[run_id].started_at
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

    def _save_quietly(self, run_id: str, status: JobStatus, what: str) -> None:
        """Save a status if possible.

        A file held by a virus scanner or sync client is not worth failing hours of work (or the
        start of the app) over: the in-memory status is what counts.
        """
        try:
            self._store.save_status(run_id, status)
        except (OSError, RunStoreError):
            logger.warning("Could not save %s of %s", what, run_id, exc_info=True)

    def _finish(
        self,
        run_id: str,
        state: JobState,
        error: str | None = None,
        job: RunningJob | None = None,
        saved: Transcript | None = None,
    ) -> None:
        """End the job; `saved` is the transcript it saved, whose counts the status keeps."""
        with self._lock:
            status = transition(self._statuses[run_id], state, at=self._now(), error=error)
            if saved is not None:
                status = status.counting(saved)
            if job is not None:
                status = status.model_copy(update={"remote_job": self._left_behind(run_id, job)})
        # Saved before anyone waiting for the end can see it, so that they may delete the run.
        # Not under the lock: a slow disk must not stop everybody who reads a status.
        try:
            self._save_quietly(run_id, status, "the status")
        finally:
            with self._lock:  # whatever went wrong, this process must not show a dead job running
                self._statuses[run_id] = status

    def _left_behind(self, run_id: str, job: RunningJob) -> str | None:
        """Return what a finished job leaves on a worker: its own address, else an older job's.

        Whatever is named here is released before the next remote job starts.
        """
        reference = job.reference
        if reference is not None:
            self._orphans[reference] = run_id
            return reference
        return next((address for address, owner in self._orphans.items() if owner == run_id), None)
