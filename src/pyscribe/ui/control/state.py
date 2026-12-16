import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED
from pyscribe.storage.instance import AlreadyRunningError
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.services import Services

MOVING = "The save folder is being changed; try again in a moment."


class SettingsKeeper:
    def __init__(self, store: SettingsStore, settings: Settings) -> None:
        self._store = store
        self.current = settings
        self._lock = threading.RLock()
        """Windows change settings at once: each change starts from the one before."""

    def save(self, settings: Settings) -> None:
        with self._lock:
            self._store.save(settings)
            self.current = settings

    def update(self, **changes: object) -> None:
        with self._lock:
            self.save(self.current.model_copy(update=changes))

    def edit(self, change: Callable[[Settings], Mapping[str, object]]) -> None:
        with self._lock:
            self.update(**change(self.current))


class WorkGuard:
    def __init__(self, services: Services) -> None:
        self._s = services
        self._lock = threading.Lock()
        self._working = 0
        self._moving = False
        self._summaries_written: set[str] = set()
        self._transcriptions_queued: set[str] = set()
        self.revision = 0
        self._listeners: list[Callable[[], None]] = []

    @contextmanager
    def work(self) -> Iterator[None]:
        with self._lock:
            if self._moving:
                raise InvalidTransitionError(MOVING)
            self._working += 1
        try:
            yield
        finally:
            with self._lock:
                self._working -= 1

    @contextmanager
    def summarizing(self, run_id: str) -> Iterator[None]:
        # A summary is written from the transcript, so it waits for the transcription, and the
        # transcription for it.
        with self._lock:
            status = self._s.jobs.watch.statuses().get(run_id)
            queued = status is not None and status.state not in FINISHED
            if queued or run_id in self._transcriptions_queued:
                msg = "Wait for the transcription to finish: the summary is written from it."
                raise InvalidTransitionError(msg)
            self._summaries_written.add(run_id)
        try:
            yield
        finally:
            with self._lock:
                self._summaries_written.discard(run_id)

    @contextmanager
    def transcribing(self, run_id: str) -> Iterator[None]:
        with self._lock:
            if run_id in self._summaries_written:
                msg = "Wait for the summary to be written, then transcribe the recording again."
                raise InvalidTransitionError(msg)
            self._transcriptions_queued.add(run_id)  # seen by a summary until queued
        try:
            yield
        finally:
            with self._lock:
                self._transcriptions_queued.discard(run_id)

    @contextmanager
    def moving(self) -> Iterator[None]:
        with self._lock:  # one step with the start of any work, so none can slip in between
            self._ensure_nothing_works()
            self._moving = True
        try:
            yield
        finally:
            with self._lock:
                self._moving = False

    def _ensure_nothing_works(self) -> None:
        if self._moving:
            raise InvalidTransitionError(MOVING)
        if self._s.recorder.status().state is not RecorderState.IDLE:
            msg = "Stop the recording before changing the folder."
            raise InvalidTransitionError(msg)
        if self._s.jobs.watch.busy:
            msg = "Wait for transcriptions to finish (or abort them) before changing the folder."
            raise InvalidTransitionError(msg)
        if self._working:
            msg = (
                "Wait for the summary or the import (or other work on the recordings) to finish "
                "before changing the folder."
            )
            raise InvalidTransitionError(msg)

    def when_changed(self, listener: Callable[[], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def changed(self) -> None:
        with self._lock:
            self.revision += 1
            listeners = list(self._listeners)
        for listener in listeners:
            listener()


class SaveFolder:
    def __init__(self, services: Services, settings: SettingsKeeper, guard: WorkGuard) -> None:
        self._s = services
        self._settings = settings
        self._guard = guard

    @property
    def path(self) -> Path:
        return self._settings.current.save_dir

    def change(self, path: Path) -> None:
        with self._guard.moving():
            folder = path.expanduser().resolve()
            if not folder.is_dir():
                msg = f"{folder} is not an existing folder. Create it first or choose another one."
                raise ValueError(msg)
            # Saved first, so a failed write leaves recordings going where the UI says they go.
            try:
                with self._s.folder_lock.moving(folder):
                    self._settings.update(save_dir=folder)
            except AlreadyRunningError as error:
                raise ValueError(str(error)) from error
            self._s.store.folders.root = folder
            self._s.jobs.load_existing(self._s.worker_runner(self._settings.current.transcription))
        self._guard.changed()
