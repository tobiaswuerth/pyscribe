"""What the job queue reports: each run's status, and whether anything is queued or running."""

from pyscribe.domain.jobs import FINISHED, JobStatus
from pyscribe.jobs.table import JobTable


class JobWatch:
    """Reads the queue's state, and waits for it to change; it changes nothing itself."""

    def __init__(self, table: JobTable) -> None:
        self._table = table

    @property
    def busy(self) -> bool:
        with self._table.lock:
            return bool(self._table.queue) or self._table.running is not None

    def status(self, run_id: str) -> JobStatus | None:
        with self._table.lock:
            return self._table.statuses.get(run_id)

    def statuses(self) -> dict[str, JobStatus]:
        with self._table.lock:
            return dict(self._table.statuses)

    def wait_finished(self, run_id: str, timeout: float) -> bool:
        def unfinished() -> bool:
            status = self._table.statuses.get(run_id)
            return status is not None and status.state not in FINISHED

        return self._table.wait_while(unfinished, timeout)
