from collections import deque
from dataclasses import dataclass

from pyscribe.domain.notes import Summary
from pyscribe.jobs.manager import JobManager
from pyscribe.summary.prompt import SummaryError
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard
from pyscribe.ui.control.summaries import AlreadySummarizingError, Summaries
from pyscribe.ui.control.worker import Worker

WAKE_S = 60.0


@dataclass(frozen=True, slots=True)
class _Failure:
    message: str
    summary_before: Summary | None


class Automation:
    """A summary takes seconds to minutes, which the job queue must not wait for."""

    def __init__(
        self,
        jobs: JobManager,
        summaries: Summaries,
        reader: RunReader,
        settings: SettingsKeeper,
        guard: WorkGuard,
    ) -> None:
        self._jobs = jobs
        self._guard = guard
        self._summaries = summaries
        self._reader = reader
        self._settings = settings
        self._worker = Worker("automation")
        self._waiting: deque[str] = deque()
        self._current: str | None = None
        self._failures: dict[str, _Failure] = {}

    @property
    def summaries(self) -> bool:
        return self._settings.current.auto_summarize

    def set_summaries(self, *, enabled: bool) -> None:
        self._settings.update(auto_summarize=enabled)

    @property
    def summarizing(self) -> str | None:
        with self._worker.lock:
            return self._current

    def problem(self, run_id: str, summary: Summary | None) -> str | None:
        with self._worker.lock:
            failure = self._failures.get(run_id)
        return (
            failure.message if failure is not None and failure.summary_before == summary else None
        )

    def start(self) -> None:
        self._jobs.when_transcribed(self._transcribed)
        self._worker.start(self._run)

    def stop(self) -> None:
        self._worker.stop()

    def _transcribed(self, run_id: str) -> None:
        if self.summaries:
            with self._worker.lock:
                self._waiting.append(run_id)
                self._worker.lock.notify_all()

    def _run(self) -> None:
        while True:
            with self._worker.lock:
                self._current = None  # after a failure is noted, so a window sees both at once
                while not self._waiting and not self._worker.stopping:
                    self._worker.lock.wait(WAKE_S)
                if self._worker.stopping:
                    return
                run_id = self._current = self._waiting.popleft()
            self._summarize(run_id)

    def _summarize(self, run_id: str) -> None:
        before = None
        try:
            before = self._reader.notes(run_id).summary
            self._summaries.summarize(run_id)
        except AlreadySummarizingError:
            return  # pressed by hand meanwhile: that summary is the one wanted
        except (*REFUSALS, SummaryError) as error:
            with self._worker.lock:
                self._failures[run_id] = _Failure(str(error), before)
            self._guard.changed()
