import threading
from collections import deque
from dataclasses import dataclass

from pyscribe.domain.notes import Summary
from pyscribe.jobs.manager import JobManager
from pyscribe.summary.prompt import SummaryError
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.control.summaries import AlreadySummarizingError, Summaries

WAKE_S = 60.0


@dataclass(frozen=True, slots=True)
class _Failure:
    message: str
    summary_before: Summary | None


class Automation:
    """A summary takes seconds to minutes, which the job queue must not wait for."""

    def __init__(
        self, jobs: JobManager, summaries: Summaries, reader: RunReader, settings: SettingsKeeper
    ) -> None:
        self._jobs = jobs
        self._summaries = summaries
        self._reader = reader
        self._settings = settings
        self._lock = threading.Condition()
        self._waiting: deque[str] = deque()
        self._current: str | None = None
        self._failures: dict[str, _Failure] = {}
        self._stopping = False
        self._thread: threading.Thread | None = None

    @property
    def summaries(self) -> bool:
        return self._settings.current.auto_summarize

    def set_summaries(self, *, enabled: bool) -> None:
        self._settings.update(auto_summarize=enabled)

    @property
    def summarizing(self) -> str | None:
        with self._lock:
            return self._current

    def problem(self, run_id: str, summary: Summary | None) -> str | None:
        with self._lock:
            failure = self._failures.get(run_id)
        return (
            failure.message if failure is not None and failure.summary_before == summary else None
        )

    def start(self) -> None:
        self._jobs.when_transcribed(self._transcribed)
        self._thread = threading.Thread(target=self._run, name="automation", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            self._stopping = True
            self._lock.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)

    def _transcribed(self, run_id: str) -> None:
        if self.summaries:
            with self._lock:
                self._waiting.append(run_id)
                self._lock.notify_all()

    def _run(self) -> None:
        while True:
            with self._lock:
                self._current = None  # after a failure is noted, so a window sees both at once
                while not self._waiting and not self._stopping:
                    self._lock.wait(WAKE_S)
                if self._stopping:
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
            with self._lock:
                self._failures[run_id] = _Failure(str(error), before)
