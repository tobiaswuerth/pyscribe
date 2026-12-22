import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import FINISHED
from pyscribe.storage.instance import AlreadyRunningError
from pyscribe.storage.runs import DELETED, RunStoreError
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.services import Services

MOVING = "The save folder is being changed; try again in a moment."
CLAIMED = "Another change to this recording is under way; try again in a moment."
_SUMMARY_UNDER_WAY = "Wait for the summary to be written, then {} the recording."
_TRANSCRIPTION_UNDER_WAY = "Wait for the transcription to finish: the summary is written from it."
_BEING_DELETED = "This recording is being deleted."
Activity = Literal["audio", "transcription", "summary", "removal"]
"""Each checks a recording and then acts on it, so `_REFUSED` keeps apart those that would act
on what another has just changed."""


class AlreadySummarizingError(InvalidTransitionError):
    pass


class TranscribingAgainError(InvalidTransitionError):
    pass


_REFUSED: dict[tuple[Activity, Activity], tuple[type[InvalidTransitionError], str]] = {
    ("audio", "audio"): (InvalidTransitionError, CLAIMED),
    ("transcription", "transcription"): (InvalidTransitionError, CLAIMED),
    ("transcription", "summary"): (
        InvalidTransitionError,
        _SUMMARY_UNDER_WAY.format("transcribe"),
    ),
    ("summary", "transcription"): (TranscribingAgainError, _TRANSCRIPTION_UNDER_WAY),
    ("summary", "summary"): (
        AlreadySummarizingError,
        "This recording is already being summarized; wait for it to finish.",
    ),
    ("removal", "audio"): (InvalidTransitionError, CLAIMED),
    ("removal", "transcription"): (
        InvalidTransitionError,
        "Abort the transcription of this recording first.",
    ),
    ("removal", "summary"): (InvalidTransitionError, _SUMMARY_UNDER_WAY.format("delete")),
    ("audio", "removal"): (InvalidTransitionError, _BEING_DELETED),
    ("transcription", "removal"): (InvalidTransitionError, _BEING_DELETED),
    ("summary", "removal"): (InvalidTransitionError, _BEING_DELETED),
    ("removal", "removal"): (InvalidTransitionError, _BEING_DELETED),
}


def existing_folder(path: Path) -> Path:
    folder = path.expanduser().resolve()
    if not folder.is_dir():
        msg = f"{folder} is not an existing folder. Create it first or choose another one."
        raise ValueError(msg)
    return folder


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
        self._under_way: dict[str, set[Activity]] = {}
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
    def hold(self, run_id: str, activity: Activity) -> Iterator[None]:
        with self._lock:
            under_way = self._under_way.setdefault(run_id, set())
            refused = next(
                (_REFUSED[pair] for held in under_way if (pair := (activity, held)) in _REFUSED),
                None,
            )
            if refused is None and activity == "summary" and self._transcribing(run_id):
                refused = (TranscribingAgainError, _TRANSCRIPTION_UNDER_WAY)
            if refused is not None:
                if not under_way:
                    del self._under_way[run_id]
                error, msg = refused
                raise error(msg)
            under_way.add(activity)
        try:
            if not self._s.store.folders.run_dir(run_id).is_dir():
                raise RunStoreError(DELETED)
            yield
        finally:
            with self._lock:
                under_way = self._under_way[run_id]
                under_way.discard(activity)
                if not under_way:
                    del self._under_way[run_id]

    def _transcribing(self, run_id: str) -> bool:
        status = self._s.jobs.watch.status(run_id)
        return status is not None and status.state not in FINISHED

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
            folder = existing_folder(path)
            # Saved first, so a failed write leaves recordings going where the UI says they go.
            try:
                with self._s.folder_lock.moving(folder):
                    self._settings.update(save_dir=folder)
            except AlreadyRunningError as error:
                raise ValueError(str(error)) from error
            self._s.store.folders.root = folder
            self._s.jobs.load_existing(self._s.worker_runner(self._settings.current.transcription))
        self._guard.changed()
