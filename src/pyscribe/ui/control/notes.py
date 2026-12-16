import os
from collections.abc import Iterable
from pathlib import Path

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import (
    Export,
    NoteFormat,
    markdown_note,
    note_file_name,
    note_recording,
    numbered_note,
    text_note,
)
from pyscribe.storage.atomic import write_text_atomic
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.outcome import Outcome, each
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard
from pyscribe.ui.formatting import format_created

NEEDS_NOTES_DIR = "Choose a folder for notes first."
_WRITERS = {"markdown": markdown_note, "text": text_note}
NOTES_FOLDERS_KEPT = 8
NOTE_NUMBERS = 99
NOTE_HEAD = 8192
"""What is read of a note to find its front matter, which is far shorter."""


class NoteExistsError(InvalidTransitionError):
    def __init__(self, path: Path) -> None:
        super().__init__(f"{path.name} is in {path.parent} already.")
        self.path = path


def _note_path(folder: Path, name: str, run_id: str) -> Path:
    # A file of that name holding another recording's note, or one of the user's own, is left alone:
    # the note gets a number instead, 'YYYYMMDD - title (2).md'.
    for number in range(1, NOTE_NUMBERS + 1):
        path = folder / (name if number == 1 else numbered_note(name, number))
        if not path.exists() or _recording_of(path) == run_id:
            return path
    msg = f"{folder} holds {NOTE_NUMBERS} notes named like {name} already; rename some of them."
    raise InvalidTransitionError(msg)


def _recording_of(path: Path) -> str | None:
    try:
        with path.open(encoding="utf-8", errors="replace") as note:
            return note_recording(note.read(NOTE_HEAD))
    except OSError:
        return None


def _offered(settings: Settings) -> tuple[Path, ...]:
    # The folder PyScribe 2.2 saved in last comes first, and a hand-edited list is cleaned: what is
    # no absolute path is left out, and what passes the limit.
    seen: dict[str, Path] = {}
    for folder in (settings.notes_dir, *settings.notes_dirs):
        if folder is not None and folder.is_absolute():
            seen.setdefault(os.path.normcase(folder), folder)
    return tuple(seen.values())[:NOTES_FOLDERS_KEPT]


def _listed(*folders: Path) -> dict[str, object]:
    # Name the first folder in `notes_dir` too, for PyScribe 2.2.
    kept = tuple(dict.fromkeys(folders))[:NOTES_FOLDERS_KEPT]
    return {"notes_dirs": kept, "notes_dir": next(iter(kept), None)}


class NoteFiles:
    def __init__(
        self, services: Services, reader: RunReader, settings: SettingsKeeper, guard: WorkGuard
    ) -> None:
        self._s = services
        self._reader = reader
        self._settings = settings
        self._guard = guard

    def markdown(self, run_id: str) -> str:
        return self._note(run_id, "markdown")[1]

    def text(self, run_id: str) -> str:
        return self._note(run_id, "text")[1]

    def _note(self, run_id: str, note_format: NoteFormat) -> tuple[str, str]:
        info = self._s.store.load_info(run_id)
        notes = self._reader.notes(run_id)
        title = notes.title or format_created(info.created)
        transcript = self._reader.transcript(run_id)
        if transcript is None and notes.summary is None:
            msg = "There is nothing to note yet: transcribe it first."
            raise InvalidTransitionError(msg)
        write = _WRITERS[note_format]
        text = write(title=title, info=info, transcript=transcript, summary=notes.summary)
        return note_file_name(title, info.created, note_format), text

    @property
    def folders(self) -> tuple[Path, ...]:
        return _offered(self._settings.current)

    @property
    def folder(self) -> Path | None:
        return next(iter(self.folders), None)

    def set_folder(self, path: Path) -> None:
        folder = path.expanduser().resolve()
        if not folder.is_dir():
            msg = f"{folder} is not an existing folder. Create it first or choose another one."
            raise ValueError(msg)
        self._settings.edit(lambda now: _listed(folder, *_offered(now)))

    def forget_folder(self, folder: Path) -> None:
        gone = folder.expanduser().resolve()
        self._settings.edit(lambda now: _listed(*(kept for kept in _offered(now) if kept != gone)))

    def save(
        self,
        run_id: str,
        *,
        replace: bool = False,
        folder: Path | None = None,
        note_format: NoteFormat = "markdown",
    ) -> Path:
        # A note of that name is replaced only when asked to: it may hold what the user added.
        folder = folder or self.folder
        if folder is None:
            raise InvalidTransitionError(NEEDS_NOTES_DIR)
        if not folder.is_dir():  # a vault that was moved must not be made again, empty
            msg = f"The notes folder {folder} is gone. Choose it again, or another one."
            raise InvalidTransitionError(msg)
        name, text = self._note(run_id, note_format)
        # A text note has no front matter to tell this recording's note from another of its name.
        path = _note_path(folder, name, run_id) if note_format == "markdown" else folder / name
        if path.exists() and not replace:
            raise NoteExistsError(path)
        write_text_atomic(path, text)
        if note_format == "markdown":
            self.set_folder(folder)
        export = Export(folder=str(folder), format=note_format, at=self._s.now())
        with self._guard.work():
            notes = self._reader.notes(run_id)
            self._s.store.save_notes(run_id, notes.model_copy(update={"exported": export}))
        self._guard.changed()
        return path

    def save_all(self, run_ids: Iterable[str]) -> Outcome:
        return each(run_ids, self.save)
