"""A crash, an outage or a transcript that could not be saved leaves a job on the worker."""

import logging

from pyscribe.domain.errors import UserError
from pyscribe.jobs.runners import CancelSignal, Runner, RunningJob
from pyscribe.jobs.status_files import save_quietly
from pyscribe.jobs.table import JobTable
from pyscribe.storage.runs import RunStore

logger = logging.getLogger(__name__)


class Orphans:
    def __init__(self, table: JobTable, store: RunStore) -> None:
        self._table = table
        self._store = store

    def release(self, runner: Runner, cancel: CancelSignal) -> None:
        with self._table.lock:
            orphans = dict(self._table.orphans)
        for reference, run_id in orphans.items():
            if cancel.is_set():
                return
            try:
                released = runner.release(reference)
            except UserError as error:
                logger.warning("Could not release the job %s: %s", reference, error)
                continue
            except Exception:
                logger.exception("Could not release the job %s", reference)
                continue
            if released:
                self._forget(run_id, reference)

    def remember(self, run_id: str, job: RunningJob) -> None:
        reference = job.reference
        if reference is None:
            return
        with self._table.lock:
            status = self._table.statuses[run_id].model_copy(update={"remote_job": reference})
            self._table.statuses[run_id] = status
        save_quietly(self._store, run_id, status, "where the job runs")

    def left_behind(self, run_id: str, job: RunningJob) -> str | None:
        # The caller holds the table's lock.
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
