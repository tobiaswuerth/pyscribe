"""Jobs run one at a time because GPU memory is the limit."""

import threading
from collections.abc import Callable
from datetime import datetime
from functools import partial
from time import monotonic

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED, RESTARTED_BY_APP, JobState, JobStatus, transition
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.jobs.loop import JobLoop
from pyscribe.jobs.runners import Resuming, Runner
from pyscribe.jobs.status_files import StatusRecovery, save_quietly
from pyscribe.jobs.table import Fresh, JobTable, Resumed
from pyscribe.jobs.watch import JobWatch
from pyscribe.storage.runs import RunStore


class JobManager:
    def __init__(
        self,
        store: RunStore,
        *,
        now: Callable[[], datetime],
        restart_message: str = RESTARTED_BY_APP,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._store = store
        self._now = now
        self._recovery = StatusRecovery(store, now, restart_message)
        self._table = JobTable()
        self._loop = JobLoop(self._table, store, now, clock)
        self._thread: threading.Thread | None = None
        self.watch = JobWatch(self._table)

    def load_existing(self, resuming: Resuming | None = None) -> None:
        """Also used after the save folder changed.

        The jobs a crash or an outage left on the worker of `resuming` are followed again.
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
        if resuming is not None:
            self._resume(resuming)

    def _resume(self, runner: Resuming) -> None:
        table = self._table
        with table.lock:
            for run_id, status in list(table.statuses.items()):
                reference = status.remote_job
                if status.state is not JobState.FAILED or reference is None:
                    continue
                if not runner.owns(reference):
                    continue
                table.orphans.pop(reference, None)
                table.statuses[run_id] = transition(status, JobState.QUEUED, at=self._now())
                table.pending[run_id] = Resumed(reference, runner)
                table.queue.append(run_id)
            table.lock.notify_all()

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
            table.pending[run_id] = Fresh(options, runner)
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
                task = table.pending.pop(run_id)
                if isinstance(task, Resumed):  # released, as every orphan, before the next job
                    table.orphans[task.reference] = run_id
                cancelled = transition(status, JobState.CANCELLED, at=self._now())
                table.statuses[run_id] = cancelled
                table.lock.notify_all()
                finish: Callable[[], None] = partial(
                    save_quietly, self._store, run_id, cancelled, "the cancelled status"
                )
            else:
                finish = table.cancels[run_id].set
        finish()  # outside the lock: it writes a file, or interrupts what the runner waits for

    def when_transcribed(self, listener: Callable[[str], None]) -> None:
        with self._table.lock:
            self._table.transcribed.append(listener)

    def forget(self, run_id: str) -> None:
        with self._table.lock:
            current = self._table.statuses.get(run_id)
            if current is not None and current.state not in FINISHED:
                msg = f"Cannot forget run {run_id} while it is {current.state}."
                raise InvalidTransitionError(msg)
            self._table.statuses.pop(run_id, None)
