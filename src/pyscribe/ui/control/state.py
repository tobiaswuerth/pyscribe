"""The settings in use, the work under way on the recordings, and the folder they are kept in."""

import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.instance import AlreadyRunningError
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.services import Services

MOVING = "The save folder is being changed; try again in a moment."


class SettingsKeeper:
    """The settings in use; a change is saved to the settings file before it takes effect."""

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
        """Save the current settings with these fields changed."""
        with self._lock:
            self.save(self.current.model_copy(update=changes))

    def edit(self, change: Callable[[Settings], Mapping[str, object]]) -> None:
        """Save the fields `change` makes of the current settings, none changing in between."""
        with self._lock:
            self.update(**change(self.current))


class WorkGuard:
    """Counts the work on the recordings, so that the save folder changes only while none runs."""

    def __init__(self, services: Services) -> None:
        self._s = services
        self._lock = threading.Lock()
        self._working = 0
        """Work on the recordings under way: a recording starting or stopping, a transcription
        being queued, a summary, an import, a title, archiving or a deletion."""
        self._moving = False
        """The save folder is being changed: no work on the recordings may start meanwhile."""
        self.revision = 0
        """Counts the changes to recordings made through this controller, for every window."""

    @contextmanager
    def work(self) -> Iterator[None]:
        """Work on the recordings in the block: the save folder cannot change meanwhile."""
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
    def moving(self) -> Iterator[None]:
        """Change the save folder in the block; refused while anything works on the recordings."""
        with self._lock:  # one step with the start of any work, so none can slip in between
            self._ensure_nothing_works()
            self._moving = True
        try:
            yield
        finally:
            with self._lock:
                self._moving = False

    def _ensure_nothing_works(self) -> None:
        """Refuse a change of folder while anything works on the recordings (hold the lock)."""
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

    def changed(self) -> None:
        with self._lock:
            self.revision += 1


class SaveFolder:
    """The folder recordings are saved in, held by this PyScribe alone."""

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
            self._s.jobs.load_existing()
        self._guard.changed()
