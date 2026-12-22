import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial

from pyscribe.domain.notes import Summary
from pyscribe.jobs.manager import JobManager
from pyscribe.summary.prompt import SummaryError
from pyscribe.ui.control.outcome import REFUSALS
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.state import (
    AlreadySummarizingError,
    SettingsKeeper,
    TranscribingAgainError,
    WorkGuard,
)
from pyscribe.ui.control.summaries import Summaries
from pyscribe.ui.control.worker import Worker

logger = logging.getLogger(__name__)
WAKE_S = 60.0


@dataclass(frozen=True, slots=True)
class _Failure:
    message: str
    summary_before: Summary | None


@dataclass(frozen=True, slots=True)
class BeingSummarized:
    run_id: str
    summary_before: Summary | None


class _Waiting:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._order: OrderedDict[str, None] = OrderedDict()
        self._unwritten: set[str] = set()

    def add(self, run_id: str) -> None:
        with self._lock:
            self._unwritten.add(run_id)
            self._order[run_id] = None

    def next(self) -> str | None:
        with self._lock:
            return self._order.popitem(last=False)[0] if self._order else None

    def clear(self) -> None:
        with self._lock:
            self._order.clear()

    def written(self, run_id: str) -> None:
        with self._lock:
            self._unwritten.discard(run_id)

    def unwritten(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._unwritten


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
        self._worker = Worker("automation", every_s=WAKE_S)
        self._lock = threading.Lock()
        self._waiting = _Waiting()
        self._current: BeingSummarized | None = None
        self._failures: dict[str, _Failure] = {}
        jobs.when_transcribed(self._transcribed)
        summaries.when_written(self._waiting.written)

    @property
    def summaries(self) -> bool:
        return self._settings.current.auto_summarize

    def set_summaries(self, *, enabled: bool) -> None:
        self._settings.update(auto_summarize=enabled)

    @property
    def summarizing(self) -> BeingSummarized | None:
        with self._lock:
            return self._current

    def problem(self, run_id: str, summary: Summary | None) -> str | None:
        with self._lock:
            failure = self._failures.get(run_id)
        return (
            failure.message if failure is not None and failure.summary_before == summary else None
        )

    def start(self) -> None:
        self._worker.start(self._turn)

    def stop(self) -> None:
        self._worker.stop()

    def _transcribed(self, run_id: str) -> None:
        if self.summaries:
            self._waiting.add(run_id)
            self._worker.wake()

    def _turn(self) -> None:
        try:
            while not self._worker.stopping:
                if not self.summaries:
                    self._waiting.clear()
                run_id = self._waiting.next()
                if run_id is None:
                    return
                self._summarize(run_id)
        finally:
            with self._lock:
                self._current = None

    def _summarize(self, run_id: str) -> None:
        before = None
        try:
            before = self._reader.notes(run_id).summary
            with self._lock:
                self._current = BeingSummarized(run_id, before)
            self._summaries.summarize(run_id, partial(self._waiting.unwritten, run_id))
        except (AlreadySummarizingError, TranscribingAgainError):
            return  # pressed by hand meanwhile, or waiting again once the transcription ends
        except Exception as error:
            # Shown on its recording, and the summaries waiting behind it are still written.
            expected = isinstance(error, (*REFUSALS, SummaryError))
            if not expected:
                logger.exception("The automatic summary of %s failed", run_id)
            message = str(error) if expected else f"{type(error).__name__}: {error}"
            with self._lock:
                self._failures[run_id] = _Failure(message, before)
            self._guard.changed()
