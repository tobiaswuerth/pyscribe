import logging
from collections.abc import Callable
from datetime import datetime
from functools import partial

from pydantic import ValidationError

from pyscribe.domain.errors import describe
from pyscribe.domain.jobs import JobState, transition
from pyscribe.domain.progress import Pace, pace_after
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript, Word
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import Done, Failed, Progress, Recognized
from pyscribe.jobs.orphans import Orphans
from pyscribe.jobs.runners import CancelSignal, RunningJob
from pyscribe.jobs.status_files import save_quietly
from pyscribe.jobs.table import Fresh, JobTable, Task
from pyscribe.storage.recognition import Recognitions
from pyscribe.storage.runs import RunStore, RunStoreError

POLL_S = 0.2
SAVE_PROGRESS_EVERY_S = 1.0
IDLE_WAKE_S = 5.0
logger = logging.getLogger(__name__)


type Keep = Callable[[tuple[Word, ...]], None]


def _keep_nothing(words: tuple[Word, ...]) -> None:
    del words  # a job followed again after a restart has no options to keep its words with


def _paced(pace: Pace | None, event: Progress, now: float) -> tuple[Pace | None, float | None]:
    if event.stage_fraction is None:
        return None, None
    pace = pace_after(pace, event.stage, now, event.stage_fraction)
    return pace, pace.remaining_s(now, event.stage_fraction)


class JobLoop:
    def __init__(
        self,
        table: JobTable,
        store: RunStore,
        now: Callable[[], datetime],
        clock: Callable[[], float],
    ) -> None:
        self._table = table
        self._store = store
        self._now = now
        self._clock = clock
        self._orphans = Orphans(table, store)
        self._recognitions = Recognitions(store.folders)

    def run(self) -> None:
        table = self._table
        while True:
            with table.lock:
                while not table.queue and not table.stopping:
                    table.lock.wait(IDLE_WAKE_S)
                if table.stopping:
                    return
                # Leaving the queue and becoming RUNNING is one step, so `cancel` never sees a
                # job that is QUEUED but no longer in the queue.
                run_id = table.queue.popleft()
                task = table.pending.pop(run_id)
                table.running = run_id
                cancel = table.cancels[run_id] = CancelSignal()
                status = transition(table.statuses[run_id], JobState.RUNNING, at=self._now())
                table.statuses[run_id] = status.model_copy(update={"backend": task.runner.name})
            try:
                self._run(run_id, task, cancel)
            except Exception:
                # Even saving the failure can fail (disk full); keep serving the queue regardless.
                logger.exception("Could not record the outcome of %s", run_id)
            finally:
                with table.lock:
                    table.running = None
                    del table.cancels[run_id]
                    table.lock.notify_all()

    def _run(self, run_id: str, task: Task, cancel: CancelSignal) -> None:
        job: RunningJob | None = None
        with self._table.lock:
            running = self._table.statuses[run_id]
        try:
            self._store.save_status(run_id, running)
            self._orphans.release(task.runner, cancel)
            job, keep = self._started(run_id, task, cancel)
            self._orphans.remember(run_id, job)
            self._follow(run_id, job, cancel, keep)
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

    def _started(self, run_id: str, task: Task, cancel: CancelSignal) -> tuple[RunningJob, Keep]:
        if not isinstance(task, Fresh):
            return task.runner.resume(task.reference, cancel), _keep_nothing
        info = self._store.load_info(run_id)
        job = task.runner.start(self._store.folders.run_dir(run_id), info, task.options, cancel)
        return job, partial(self._keep, run_id, info, task.options)

    def _follow(self, run_id: str, job: RunningJob, cancel: CancelSignal, keep: Keep) -> None:
        last_save: float | None = None
        pace: Pace | None = None
        while True:
            if cancel.is_set():
                job.cancel()
                self._finish(run_id, JobState.CANCELLED, job=job)
                return
            event = job.poll(POLL_S)
            if isinstance(event, Progress):
                now = self._clock()
                pace, remaining_s = _paced(pace, event, now)
                with self._table.lock:
                    status = self._table.statuses[run_id].with_progress(
                        event.stage,
                        event.fraction,
                        stage_fraction=event.stage_fraction,
                        remaining_s=remaining_s,
                    )
                    self._table.statuses[run_id] = status
                if last_save is None or now - last_save >= SAVE_PROGRESS_EVERY_S:
                    last_save = now
                    save_quietly(self._store, run_id, status, "the progress")
            elif isinstance(event, Recognized):
                keep(event.words)
            elif isinstance(event, Done):
                started_at = self._table.statuses[run_id].started_at
                saved = event.transcript.model_copy(update={"job_started_at": started_at})
                self._store.save_transcript(run_id, saved)
                self._quietly(run_id, "delete the kept words", self._recognitions.forget)
                self._acknowledge(run_id, job)
                self._finish(run_id, JobState.DONE, job=job, saved=saved)
                return
            elif isinstance(event, Failed):
                self._finish(run_id, JobState.FAILED, event.error, job)
                return

    def _keep(
        self, run_id: str, info: RunInfo, options: TranscriptionOptions, words: tuple[Word, ...]
    ) -> None:
        save = self._recognitions.save
        self._quietly(run_id, "keep the recognized words", save, info, options, words)

    def _quietly[*A](
        self, run_id: str, what: str, action: Callable[[str, *A], None], *args: *A
    ) -> None:
        # The kept words only spare time: losing them is not worth failing the job over.
        try:
            action(run_id, *args)
        except (OSError, RunStoreError, ValidationError):
            logger.warning("Could not %s of %s", what, run_id, exc_info=True)

    def _acknowledge(self, run_id: str, job: RunningJob) -> None:
        try:
            job.acknowledge()
        except Exception:
            logger.warning("Could not delete the finished job of %s", run_id, exc_info=True)

    def _finish(
        self,
        run_id: str,
        state: JobState,
        error: str | None = None,
        job: RunningJob | None = None,
        saved: Transcript | None = None,
    ) -> None:
        with self._table.lock:
            status = transition(self._table.statuses[run_id], state, at=self._now(), error=error)
            if saved is not None:
                status = status.counting(saved)
            if job is not None:
                left_behind = self._orphans.left_behind(run_id, job)
                status = status.model_copy(update={"remote_job": left_behind})
        # Saved before anyone waiting for the end can see it, so that they may delete the run.
        # Not under the lock: a slow disk must not stop everybody who reads a status.
        try:
            save_quietly(self._store, run_id, status, "the status")
        finally:
            # Whatever went wrong, this process must not show a dead job running.
            with self._table.lock:
                self._table.statuses[run_id] = status
                if state is JobState.DONE:
                    for listener in self._table.transcribed:
                        listener(run_id)
