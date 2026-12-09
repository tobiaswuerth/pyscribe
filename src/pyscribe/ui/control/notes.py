"""A recording as a Markdown note: copied, or saved as a file in one of the notes folders."""

import os
from collections.abc import Iterable
from pathlib import Path

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.notes import markdown_note, note_file_name, note_recording, numbered_note
from pyscribe.storage.atomic import write_text_atomic
from pyscribe.storage.settings import Settings
from pyscribe.ui.control.outcome import Outcome, each
from pyscribe.ui.control.runs import RunReader
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.state import SettingsKeeper
from pyscribe.ui.formatting import format_created

NEEDS_NOTES_DIR = "Choose a folder for notes first."
NOTES_FOLDERS_KEPT = 8
"""How many of the folders notes were saved in are offered, the latest first."""
NOTE_NUMBERS = 99
"""How many notes may share a name, numbered, before saving one more is refused."""
NOTE_HEAD = 8192
"""What is read of a note to find its front matter, which is far shorter."""


class NoteExistsError(InvalidTransitionError):
    """A note of that name is in the notes folder; it is replaced only when asked to."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path.name} is in {path.parent} already.")
        self.path = path


def _note_path(folder: Path, name: str, run_id: str) -> Path:
    """Return where a recording's note goes: its note of that name, else the first free name.

    A file of that name holding another recording's note, or one of the user's own, is left alone:
    the note gets a number instead, 'YYYYMMDD - title (2).md'.
    """
    for number in range(1, NOTE_NUMBERS + 1):
        path = folder / (name if number == 1 else numbered_note(name, number))
        if not path.exists() or _recording_of(path) == run_id:
            return path
    msg = f"{folder} holds {NOTE_NUMBERS} notes named like {name} already; rename some of them."
    raise InvalidTransitionError(msg)


def _recording_of(path: Path) -> str | None:
    """Read which recording a note in the notes folder was made of; None if it is not one."""
    try:
        with path.open(encoding="utf-8", errors="replace") as note:
            return note_recording(note.read(NOTE_HEAD))
    except OSError:
        return None


def _offered(settings: Settings) -> tuple[Path, ...]:
    """Return the notes folders to offer, the latest first, each once.

    The folder PyScribe 2.2 saved in last comes first, and a hand-edited list is cleaned: what is
    no absolute path is left out, and what passes the limit.
    """
    seen: dict[str, Path] = {}
    for folder in (settings.notes_dir, *settings.notes_dirs):
        if folder is not None and folder.is_absolute():
            seen.setdefault(os.path.normcase(folder), folder)
    return tuple(seen.values())[:NOTES_FOLDERS_KEPT]


def _listed(*folders: Path) -> dict[str, object]:
    """Return the settings that list these folders (each once), and name the first for 2.2."""
    kept = tuple(dict.fromkeys(folders))[:NOTES_FOLDERS_KEPT]
    return {"notes_dirs": kept, "notes_dir": next(iter(kept), None)}


class NoteFiles:
    """The recordings' Markdown notes and the folder they are saved in (an Obsidian vault, say)."""

    def __init__(self, services: Services, reader: RunReader, settings: SettingsKeeper) -> None:
        self._s = services
        self._reader = reader
        self._settings = settings

    def markdown(self, run_id: str) -> str:
        """Render the entry as a Markdown note (front matter, summary, transcript)."""
        return self._note(run_id)[1]

    def _note(self, run_id: str) -> tuple[str, str]:
        """Return the entry's note: its file name and its Markdown."""
        info = self._s.store.load_info(run_id)
        notes = self._reader.notes(run_id)
        title = notes.title or format_created(info.created)
        transcript = self._reader.transcript(run_id)
        if transcript is None and notes.summary is None:
            msg = "There is nothing to note yet: transcribe it first."
            raise InvalidTransitionError(msg)
        text = markdown_note(title=title, info=info, transcript=transcript, summary=notes.summary)
        return note_file_name(title, info.created), text

    @property
    def folders(self) -> tuple[Path, ...]:
        """The folders notes were saved in, the latest first."""
        return _offered(self._settings.current)

    @property
    def folder(self) -> Path | None:
        """The folder notes were saved in last, where saving several goes."""
        return next(iter(self.folders), None)

    def set_folder(self, path: Path) -> None:
        """Put a folder first on the list, where the next notes go."""
        folder = path.expanduser().resolve()
        if not folder.is_dir():
            msg = f"{folder} is not an existing folder. Create it first or choose another one."
            raise ValueError(msg)
        self._settings.edit(lambda now: _listed(folder, *_offered(now)))

    def forget_folder(self, folder: Path) -> None:
        """Take a folder off the list; the notes in it stay."""
        gone = folder.expanduser().resolve()
        self._settings.edit(lambda now: _listed(*(kept for kept in _offered(now) if kept != gone)))

    def save(self, run_id: str, *, replace: bool = False, folder: Path | None = None) -> Path:
        """Save the entry's Markdown note in a notes folder as 'YYYYMMDD - title.md'.

        It goes in `folder`, else in the latest; that folder becomes the latest. A note of that
        name is replaced only when asked to: it may hold what the user added.
        """
        folder = folder or self.folder
        if folder is None:
            raise InvalidTransitionError(NEEDS_NOTES_DIR)
        if not folder.is_dir():  # a vault that was moved must not be made again, empty
            msg = f"The notes folder {folder} is gone. Choose it again, or another one."
            raise InvalidTransitionError(msg)
        name, text = self._note(run_id)
        path = _note_path(folder, name, run_id)
        if path.exists() and not replace:
            raise NoteExistsError(path)
        write_text_atomic(path, text)
        self.set_folder(folder)
        return path

    def save_all(self, run_ids: Iterable[str]) -> Outcome:
        """Save the notes of several entries; one whose file exists is skipped, not replaced."""
        return each(run_ids, self.save)
