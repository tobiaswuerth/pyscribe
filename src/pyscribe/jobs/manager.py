"""The job queue. One background thread runs jobs one at a time (GPU memory is the limit).

Statuses live in memory for the UI and are persisted to each run's transcription.json, so they
survive restarts; jobs that were unfinished at exit are marked failed on the next start (or done,
if their transcript had been saved). A job that runs on a remote worker is recorded with the run,
so the next remote job can delete what a crash left on the worker.
"""

import threading
from collections.abc import Callable
from datetime import datetime
from functools import partial

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, RESTARTED_BY_APP, JobState, JobStatus, transition
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.loop import JobLoop
from pyscribe.jobs.runners import Runner
from pyscribe.jobs.status_files import StatusRecovery, save_quietly
from pyscribe.jobs.table import JobTable
from pyscribe.jobs.watch import JobWatch
from pyscribe.storage.runs import RunStore


class JobManager:
    """Queues runs for transcription (`watch` reports on them); its thread runs a `JobLoop`."""

    def __init__(
        self,
        store: RunStore,
        *,
        now: Callable[[], datetime],
        restart_message: str = RESTARTED_BY_APP,
    ) -> None:
        self._store = store
        self._now = now
        self._recovery = StatusRecovery(store, now, restart_message)
        self._table = JobTable()
        self._loop = JobLoop(self._table, store, now)
        self._thread: threading.Thread | None = None
        self.watch = JobWatch(self._table)
        """What the queue reports, and waits for it to change."""

    def load_existing(self) -> None:
        """Read persisted statuses of all runs and fail the ones left unfinished by a crash.

        Also used after the save folder changed; only allowed while no job is queued or running.
        """
        table = self._table
        with table.lock:
            if table.queue or table.running is not None:
                msg = "Wait for the running transcriptions to finish or abort them first."
                raise InvalidTransitionError(msg)
            table.statuses.clear()
            table.orphans.clear()
        for entry in self._store.listing.runs():
            recovered = self._recovery.load(entry.id)
            if recovered is None:
                continue
            with table.lock:
                table.statuses[entry.id] = recovered
                if recovered.remote_job is not None:
                    table.orphans[recovered.remote_job] = entry.id

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop.run, name="jobs", daemon=True)
        self._thread.start()

    def shutdown(self, timeout: float = 10.0) -> None:
        table = self._table
        with table.lock:
            table.stopping = True
            running = table.cancels[table.running] if table.running is not None else None
            table.lock.notify_all()
        if running is not None:
            running.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def enqueue(self, run_id: str, options: TranscriptionOptions, runner: Runner) -> None:
        """Queue a run to be transcribed with these options on this runner."""
        table = self._table
        with table.lock:
            current = table.statuses.get(run_id, JobStatus(state=JobState.DONE))
            if current.state not in FINISHED or run_id in table.queueing:
                msg = f"Run {run_id} is already {current.state}."
                raise InvalidTransitionError(msg)
            status = transition(current, JobState.QUEUED, at=self._now())
            status = status.model_copy(update={"model": options.model})
            table.queueing.add(run_id)
        try:
            self._store.save_status(run_id, status)  # first, so a failed write changes nothing
        except BaseException:
            with table.lock:
                table.queueing.discard(run_id)
            raise
        with table.lock:
            table.queueing.discard(run_id)
            if current.remote_job is not None:
                table.orphans[current.remote_job] = run_id
            table.statuses[run_id] = status
            table.pending[run_id] = (options, runner)
            table.queue.append(run_id)
            table.lock.notify_all()

    def cancel(self, run_id: str) -> None:
        table = self._table
        with table.lock:
            status = table.statuses.get(run_id)
            if status is None or status.state in FINISHED:
                return
            if run_id in table.pending:
                table.queue.remove(run_id)
                del table.pending[run_id]
                cancelled = transition(status, JobState.CANCELLED, at=self._now())
                table.statuses[run_id] = cancelled
                table.lock.notify_all()
                finish: Callable[[], None] = partial(
                    save_quietly, self._store, run_id, cancelled, "the cancelled status"
                )
            else:
                finish = table.cancels[run_id].set
        finish()  # outside the lock: it writes a file, or interrupts what the runner waits for

    def forget(self, run_id: str) -> None:
        """Drop a finished job from memory (its run folder is about to be deleted)."""
        with self._table.lock:
            current = self._table.statuses.get(run_id)
            if current is not None and current.state not in FINISHED:
                msg = f"Cannot forget run {run_id} while it is {current.state}."
                raise InvalidTransitionError(msg)
            self._table.statuses.pop(run_id, None)
