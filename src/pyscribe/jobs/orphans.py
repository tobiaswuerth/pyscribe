"""Jobs that runs left on a remote worker, deleted there before the next remote job starts.

A crash, an outage or a transcript that could not be saved leaves a job on the worker. Its address
stays in the status of its run until a runner that owns it has released it.
"""

import logging

from pyscribe.jobs.runners import CancelSignal, Runner, RunningJob
from pyscribe.jobs.status_files import save_quietly
from pyscribe.jobs.table import JobTable
from pyscribe.storage.runs import RunStore

logger = logging.getLogger(__name__)


class Orphans:
    """Records where remote jobs run, and releases the ones that were left behind.

    They are kept in the table's `orphans` and in the statuses of their runs.
    """

    def __init__(self, table: JobTable, store: RunStore) -> None:
        self._table = table
        self._store = store

    def release(self, runner: Runner, cancel: CancelSignal) -> None:
        """Delete the jobs a crash left on the backend, if this runner is the one that owns them."""
        with self._table.lock:
            orphans = dict(self._table.orphans)
        for reference, run_id in orphans.items():
            if cancel.is_set():
                return
            try:
                released = runner.release(reference)
            except Exception:
                logger.warning("Could not release the job %s", reference, exc_info=True)
                continue
            if released:
                self._forget(run_id, reference)

    def remember(self, run_id: str, job: RunningJob) -> None:
        """Record where a remote job runs, so that a crash cannot leave it behind unnoticed."""
        reference = job.reference
        if reference is None:
            return
        with self._table.lock:
            status = self._table.statuses[run_id].model_copy(update={"remote_job": reference})
            self._table.statuses[run_id] = status
        save_quietly(self._store, run_id, status, "where the job runs")

    def left_behind(self, run_id: str, job: RunningJob) -> str | None:
        """Return what a finished job leaves on a worker: its own address, else an older job's.

        Whatever is named here is released before the next remote job starts. The caller holds
        the table's lock.
        """
        reference = job.reference
        if reference is not None:
            self._table.orphans[reference] = run_id
            return reference
        return next(
            (address for address, owner in self._table.orphans.items() if owner == run_id), None
        )

    def _forget(self, run_id: str, reference: str) -> None:
        with self._table.lock:
            self._table.orphans.pop(reference, None)
            status = self._table.statuses.get(run_id)
            if status is None or status.remote_job != reference:
                return
            status = status.model_copy(update={"remote_job": None})
            self._table.statuses[run_id] = status
        save_quietly(self._store, run_id, status, "the status without the released job")
