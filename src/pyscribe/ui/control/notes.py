import os
import threading
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import (
    Export,
    NoteFormat,
    format_created,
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
from pyscribe.ui.control.state import SettingsKeeper, WorkGuard, existing_folder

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


def free_path(folder: Path, name: str, usable: Callable[[Path], bool]) -> Path:
    # A file of that name holding another recording's note, or one of the user's own, is left alone:
    # the note gets a number instead, 'YYYYMMDD - title (2).md'.
    for number in range(1, NOTE_NUMBERS + 1):
        path = folder / (name if number == 1 else numbered_note(name, number))
        if usable(path):
            return path
    msg = f"{folder} holds {NOTE_NUMBERS} files named like {name} already; rename some of them."
    raise InvalidTransitionError(msg)


def _owner(
    run_id: str, exports: tuple[Export, ...], note_format: NoteFormat
) -> Callable[[Path], bool]:
    if note_format == "markdown":
        return lambda path: _recording_of(path) == run_id
    # A text note has no front matter: it is this recording's when the recording saved it there.
    return lambda path: any(
        e.file == path.name and _same_folder(Path(e.folder), path.parent) for e in exports
    )


def _same_folder(recorded: Path, folder: Path) -> bool:
    # One may name it through a link, or as it was typed.
    return os.path.normcase(recorded.resolve()) == os.path.normcase(folder.resolve())


def _list_first(settings: SettingsKeeper, folder: Path, resolved: Path) -> None:
    settings.edit(lambda now: _listed(resolved, *_others(now, folder, resolved)))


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


def _others(settings: Settings, folder: Path, resolved: Path) -> tuple[Path, ...]:
    # A listed folder may lead elsewhere by now: a vault that moved and left a link behind.
    return tuple(kept for kept in _offered(settings) if kept not in (folder, resolved))


def _listed(*folders: Path) -> dict[str, object]:
    # Name the first folder in `notes_dir` too, for PyScribe 2.2.
    return {"notes_dirs": folders, "notes_dir": next(iter(folders), None)}


class NoteFiles:
    def __init__(
        self, services: Services, reader: RunReader, settings: SettingsKeeper, guard: WorkGuard
    ) -> None:
        self._s = services
        self._reader = reader
        self._settings = settings
        self._guard = guard
        self._writing = threading.Lock()  # two notes of one name never both take it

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
        _list_first(self._settings, path, existing_folder(path))

    def forget_folder(self, folder: Path) -> None:
        resolved = folder.resolve()
        self._settings.edit(lambda now: _listed(*_others(now, folder, resolved)))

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
        with self._guard.work(), self._writing:
            name, text = self._note(run_id, note_format)
            before = self._reader.notes(run_id).exports
            owned = _owner(run_id, before, note_format)
            path = free_path(folder, name, lambda p: not p.exists() or owned(p))
            if path.exists() and not replace:
                raise NoteExistsError(path)
            # Recorded first: a text note is this recording's only while its record says so.
            export = Export(
                folder=str(folder), format=note_format, file=path.name, at=self._s.now()
            )
            self._reader.change_notes(run_id, lambda notes: notes.with_export(export))
            try:
                write_text_atomic(path, text)
            except OSError as error:
                self._reader.change_notes(
                    run_id, lambda notes: notes.model_copy(update={"exports": before})
                )
                msg = (
                    f"{path.name} could not be written in {folder} ({error.strerror or error}). "
                    "Choose a folder you can write to, or close whatever uses that file."
                )
                raise InvalidTransitionError(msg) from error
        if note_format == "markdown":
            _list_first(self._settings, folder, folder.resolve())
        self._guard.changed()
        return path

    def save_all(self, run_ids: Iterable[str], folder: Path | None = None) -> Outcome:
        return each(run_ids, partial(self.save, folder=folder))
