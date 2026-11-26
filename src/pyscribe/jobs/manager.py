"""The job queue. One background thread runs jobs one at a time (GPU memory is the limit).

Statuses live in memory for the UI and are persisted to each run's transcription.json, so they
survive restarts; jobs that were unfinished at exit are marked failed on the next start.
"""

import logging
import threading
from collections import deque
from collections.abc import Callable
from datetime import datetime
from time import monotonic

from pydantic import ValidationError

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, JobState, JobStatus, recover_after_restart, transition
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress
from pyscribe.jobs.runners import Runner, RunningJob
from pyscribe.storage.runs import STATUS_FILE, RunStore

POLL_S = 0.2
SAVE_PROGRESS_EVERY_S = 1.0
logger = logging.getLogger(__name__)


class JobManager:
    def __init__(self, store: RunStore, *, now: Callable[[], datetime]) -> None:
        self._store = store
        self._now = now
        self._lock = threading.Condition()
        self._statuses: dict[str, JobStatus] = {}
        self._pending: dict[str, tuple[TranscriptionOptions, Runner]] = {}
        self._queue: deque[str] = deque()
        self._cancel: set[str] = set()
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
        for entry in self._store.list_runs():
            try:
                status = self._store.load_status(entry.id)
            except (OSError, UnicodeDecodeError, ValidationError) as error:
                with self._lock:
                    self._statuses[entry.id] = self._unreadable(error)
                continue
            if status is None:
                continue
            recovered = recover_after_restart(status, at=self._now())
            if recovered != status:
                self._store.save_status(entry.id, recovered)
            with self._lock:
                self._statuses[entry.id] = recovered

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
            if self._running is not None:
                self._cancel.add(self._running)
            self._lock.notify_all()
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
            if current.state not in FINISHED:
                msg = f"Run {run_id} is already {current.state}."
                raise InvalidTransitionError(msg)
            status = transition(current, JobState.QUEUED, at=self._now())
            status = status.model_copy(update={"model": options.model})
            self._store.save_status(run_id, status)  # first, so a failed write changes nothing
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
                self._set(run_id, transition(status, JobState.CANCELLED, at=self._now()))
            else:
                self._cancel.add(run_id)
                self._lock.notify_all()

    def wait_finished(self, run_id: str, timeout: float) -> bool:
        end = monotonic() + timeout
        with self._lock:
            while (s := self._statuses.get(run_id)) is not None and s.state not in FINISHED:
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self._lock.wait(remaining)
        return True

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
        end = monotonic() + timeout
        with self._lock:
            while self._queue or self._running is not None:
                remaining = end - monotonic()
                if remaining <= 0:
                    return False
                self._lock.wait(remaining)
        return True

    def _set(self, run_id: str, status: JobStatus) -> None:
        """Publish first: this process acts on the in-memory state even if the write fails."""
        self._statuses[run_id] = status
        self._store.save_status(run_id, status)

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
                status = transition(self._statuses[run_id], JobState.RUNNING, at=self._now())
                self._statuses[run_id] = status.model_copy(update={"backend": runner.name})
            try:
                self._run(run_id, options, runner)
            except Exception:
                # Even saving the failure can fail (disk full); keep serving the queue regardless.
                logger.exception("Could not record the outcome of %s", run_id)
            finally:
                with self._lock:
                    self._running = None
                    self._cancel.discard(run_id)
                    self._lock.notify_all()

    def _run(self, run_id: str, options: TranscriptionOptions, runner: Runner) -> None:
        """Run one job. Whatever goes wrong fails this job only; the queue thread must survive."""
        job: RunningJob | None = None
        with self._lock:
            running = self._statuses[run_id]
        try:
            self._store.save_status(run_id, running)
            job = runner.start(self._store.run_dir(run_id), self._store.load_info(run_id), options)
            self._follow(run_id, job)
        except Exception as error:
            logger.exception("Transcription of %s failed", run_id)
            if job is not None and not job.finished:
                try:
                    job.cancel()
                except Exception:
                    # The job's own failure is what the user needs to see, not this one.
                    logger.exception("Could not stop the failed job of %s", run_id)
            self._finish(run_id, JobState.FAILED, error=f"{type(error).__name__}: {error}")

    def _follow(self, run_id: str, job: RunningJob) -> None:
        last_save = 0.0
        while True:
            with self._lock:
                cancel = run_id in self._cancel
            if cancel:
                job.cancel()
                self._finish(run_id, JobState.CANCELLED)
                return
            event = job.poll(POLL_S)
            if isinstance(event, Progress):
                with self._lock:
                    status = self._statuses[run_id].with_progress(event.stage, event.fraction)
                    self._statuses[run_id] = status
                if monotonic() - last_save >= SAVE_PROGRESS_EVERY_S:
                    last_save = monotonic()
                    self._save_progress(run_id, status)
            elif isinstance(event, Done):
                self._store.save_transcript(run_id, event.transcript)
                self._finish(run_id, JobState.DONE)
                return
            elif isinstance(event, Failed):
                self._finish(run_id, JobState.FAILED, error=event.error)
                return

    def _save_progress(self, run_id: str, status: JobStatus) -> None:
        """Save a progress snapshot if possible; only the start and outcome of a job must be saved.

        Progress is saved so a restart can tell what was running. A snapshot that cannot be
        written (a virus scanner or sync client holds the file) is not worth failing hours of
        work over.
        """
        try:
            self._store.save_status(run_id, status)
        except OSError:
            logger.warning("Could not save the progress of %s", run_id, exc_info=True)

    def _finish(self, run_id: str, state: JobState, error: str | None = None) -> None:
        with self._lock:
            self._set(
                run_id, transition(self._statuses[run_id], state, at=self._now(), error=error)
            )
