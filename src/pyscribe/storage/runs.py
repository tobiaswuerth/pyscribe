import json
import logging
import re
import shutil
import threading
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from pyscribe.domain.cuts import Cut
from pyscribe.domain.file_names import (
    INFO_FILE,
    NOTES_FILE,
    RECOGNITION_FILE,
    STATUS_FILE,
    TRANSCRIPT_JSON,
    TRANSCRIPT_TXT,
    WAVE_FILE,
)
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript, format_transcript, kept_transcript
from pyscribe.storage.atomic import sweep_stale_temps, write_texts_together

_TOMBSTONE = ".deleting-"
DELETED = "It was deleted already."
_STAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
_STAMP_LENGTH = len("2026-11-26_09-30-00")
_RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(-\d+)?$")
logger = logging.getLogger(__name__)


def _sort_key(entry: "RunEntry") -> tuple[datetime, str, int]:
    # The start is not read from the folder name, whose clock is turned back at a daylight saving
    # change and carried across time zones. The number tells runs of the same second apart (-2 after
    # the first).
    stamp = entry.id[:_STAMP_LENGTH]
    number = entry.id[_STAMP_LENGTH + 1 :]
    return _began(entry, stamp), stamp, int(number or 1)


def _began(entry: "RunEntry", stamp: str) -> datetime:
    try:
        info = entry.info
        began = info.created if info else datetime.strptime(stamp, _STAMP_FORMAT).astimezone()
        return began.astimezone(UTC)
    except (ValueError, OverflowError, OSError):  # no clock gives it, or Windows cannot place it
        return datetime.min.replace(tzinfo=UTC)


class RunStoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RunEntry:
    id: str
    info: RunInfo | None
    problem: str | None = None
    notes: RunNotes = field(default_factory=RunNotes)
    transcribed: bool = False
    """Whether it can be read is found out when it is opened."""


class RunFolders:
    # Its lock serialises reads and writes, because on Windows replacing a file fails while another
    # thread has it open.

    def __init__(self, root: Path) -> None:
        self.root = root
        self.lock = threading.RLock()
        self._swept: set[Path] = set()

    def run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            msg = f"Invalid run id {run_id!r}; expected a folder name like 2026-11-26_09-30-00."
            raise RunStoreError(msg)
        return self.root / run_id

    def create(self, created: datetime) -> tuple[str, Path]:
        base = created.strftime(_STAMP_FORMAT)
        with self.lock:
            self.root.mkdir(parents=True, exist_ok=True)
            for n in range(1, 1000):
                run_id = base if n == 1 else f"{base}-{n}"
                path = self.root / run_id
                try:
                    path.mkdir()
                except FileExistsError:
                    continue
                return run_id, path
        msg = f"Could not create a run folder for {base} in {self.root}."
        raise RunStoreError(msg)

    def ids(self) -> list[str]:
        """Also those without metadata (an upload that was killed)."""
        if not self.root.is_dir():
            return []
        return [p.name for p in self.root.iterdir() if p.is_dir() and _RUN_ID.fullmatch(p.name)]

    def modified_at(self, run_id: str) -> datetime:
        return datetime.fromtimestamp(self.run_dir(run_id).stat().st_mtime, UTC)

    def delete(self, run_id: str) -> None:
        # The folder is renamed first, which fails cleanly while another program (a player) holds a
        # file in it; the renamed folder is then emptied. What cannot be removed from it is left for
        # the next start to sweep; the run is gone either way.
        with self.lock:
            folder = self.run_dir(run_id)
            tombstone = self.root / f"{_TOMBSTONE}{run_id}-{uuid4().hex[:8]}"
            try:
                folder.rename(tombstone)
            except FileNotFoundError as error:  # another window deleted it meanwhile
                raise RunStoreError(DELETED) from error
            except OSError as error:
                msg = (
                    f"Could not delete {folder}: {error}. Close whatever uses its files (a "
                    "player?), then delete the recording again."
                )
                raise RunStoreError(msg) from error
            _remove_tree(tombstone)

    def sweep_deleted(self) -> None:
        """Finish the deletions that a crash or a locked file interrupted."""
        with self.lock:
            if self.root in self._swept:
                return
            self._swept.add(self.root)
            for path in self.root.iterdir():
                if path.name.startswith(_TOMBSTONE) and path.is_dir():
                    _remove_tree(path)

    def sweep(self, run_dir: Path) -> None:
        """Remove what killed processes left of atomic writes."""
        with self.lock:
            if run_dir not in self._swept:
                self._swept.add(run_dir)
                sweep_stale_temps(run_dir)

    def write(self, run_id: str, texts: Mapping[str, str]) -> None:
        with self.lock:
            run_dir = existing_run(self, run_id)
            self.sweep(run_dir)
            write_texts_together(run_dir, texts)

    def read(self, run_id: str, name: str) -> str:
        with self.lock:
            return (self.run_dir(run_id) / name).read_text(encoding="utf-8-sig")


class RunStore:
    """The only writer of the metadata files."""

    def __init__(self, root: Path) -> None:
        self.folders = RunFolders(root)
        self.listing = RunListing(self)
        self.audio = AudioFiles(self)
        self.cuts = RunCuts(self)

    def save_info(self, info: RunInfo) -> None:
        self.folders.write(info.id, {INFO_FILE: info.model_dump_json(indent=2)})

    def load_info(self, run_id: str) -> RunInfo:
        info = RunInfo.model_validate_json(self.folders.read(run_id, INFO_FILE))
        return info.model_copy(update={"id": run_id})

    def save_status(self, run_id: str, status: JobStatus) -> None:
        self.folders.write(run_id, {STATUS_FILE: status.model_dump_json(indent=2)})

    def load_status(self, run_id: str) -> JobStatus | None:
        if not (self.folders.run_dir(run_id) / STATUS_FILE).exists():
            return None
        return _parse_status(self.folders.read(run_id, STATUS_FILE))

    def save_transcript(self, run_id: str, transcript: Transcript) -> None:
        with self.folders.lock:
            existing_run(self.folders, run_id)
            text = _searchable(transcript, self.load_info(run_id))
            stored = transcript.model_dump_json(indent=2)
            self.folders.write(run_id, {TRANSCRIPT_TXT: text, TRANSCRIPT_JSON: stored})

    def has_transcript(self, run_id: str) -> bool:
        return (self.folders.run_dir(run_id) / TRANSCRIPT_JSON).exists()

    def load_transcript(self, run_id: str) -> Transcript | None:
        if not self.has_transcript(run_id):
            return None
        return Transcript.model_validate_json(self.folders.read(run_id, TRANSCRIPT_JSON))

    def save_notes(self, run_id: str, notes: RunNotes) -> None:
        self.folders.write(run_id, {NOTES_FILE: notes.model_dump_json(indent=2)})

    def load_notes(self, run_id: str) -> RunNotes:
        if not (self.folders.run_dir(run_id) / NOTES_FILE).exists():
            return RunNotes()
        return RunNotes.model_validate_json(self.folders.read(run_id, NOTES_FILE))


class RunListing:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    def runs(self) -> list[RunEntry]:
        folders = self._store.folders
        if not folders.root.is_dir():
            return []
        folders.sweep_deleted()
        found = [
            self._entry(path.name)
            for path in folders.root.iterdir()
            if path.is_dir() and _RUN_ID.fullmatch(path.name) and (path / INFO_FILE).exists()
        ]
        entries = [entry for entry in found if entry is not None]
        return sorted(entries, key=_sort_key, reverse=True)

    def entry(self, run_id: str) -> RunEntry | None:
        folders = self._store.folders
        if not _RUN_ID.fullmatch(run_id) or not (folders.run_dir(run_id) / INFO_FILE).exists():
            return None
        return self._entry(run_id)

    def _entry(self, run_id: str) -> RunEntry | None:
        store = self._store
        run_dir = store.folders.run_dir(run_id)
        store.folders.sweep(run_dir)
        try:
            info = store.load_info(run_id)
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            if not run_dir.is_dir():
                return None
            problem = f"{INFO_FILE} in {run_dir} cannot be read: {error}"
            return RunEntry(run_id, None, problem)
        transcribed = store.has_transcript(run_id)
        try:
            return RunEntry(run_id, info, notes=store.load_notes(run_id), transcribed=transcribed)
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            problem = (
                f"{NOTES_FILE} in {run_dir} cannot be read ({error}); "
                "fix it to keep the title, summary and archiving, or delete it."
            )
            return RunEntry(run_id, info, problem, transcribed=transcribed)


READ_WAIT_S = 60.0
"""How long deleting audio waits for the player to finish reading it."""


class RunCuts:
    def __init__(self, store: RunStore) -> None:
        self._store = store

    def change(self, run_id: str, change: Callable[[RunInfo], tuple[Cut, ...]]) -> RunInfo:
        """One change at a time, read to written; the text of the transcript follows."""
        store = self._store
        with store.folders.lock:
            existing_run(store.folders, run_id)
            info, transcript = store.load_info(run_id), store.load_transcript(run_id)
            changed = info.model_copy(update={"cuts": change(info)})
            text = {TRANSCRIPT_TXT: _searchable(transcript, changed)} if transcript else {}
            store.folders.write(run_id, {**text, INFO_FILE: changed.model_dump_json(indent=2)})
            return changed


class AudioFiles:
    # Windows cannot delete a file that is open: deleting waits for the readings of the audio to
    # end, and none starts meanwhile.

    def __init__(self, store: RunStore, *, read_wait_s: float = READ_WAIT_S) -> None:
        self._store = store
        self._read_wait_s = read_wait_s
        self._readers = threading.Condition()
        self._reading: Counter[str] = Counter()
        self._released: Counter[str] = Counter()

    @contextmanager
    def reading(self, run_id: str) -> Iterator[list[Path]]:
        with self._readers:
            if self._released[run_id]:
                msg = f"The audio of {run_id} is being deleted."
                raise FileNotFoundError(msg)
            self._reading[run_id] += 1
        try:
            yield self.paths(run_id)
        finally:
            with self._readers:
                self._reading[run_id] -= 1
                self._readers.notify_all()

    @contextmanager
    def released(self, run_id: str) -> Iterator[None]:
        with self._readers:
            self._released[run_id] += 1
            read = self._readers.wait_for(lambda: not self._reading[run_id], self._read_wait_s)
        try:
            if not read:
                msg = "The audio is still being read for the player; delete it again in a moment."
                raise RunStoreError(msg)
            yield
        finally:
            with self._readers:
                self._released[run_id] -= 1

    def leaving(self, run_id: str) -> bool:
        with self._readers:
            return self._released[run_id] > 0

    def size(self, run_id: str) -> int:
        with self._store.folders.lock:
            return sum(p.stat().st_size for p in self.paths(run_id))

    def paths(self, run_id: str) -> list[Path]:
        store = self._store
        with store.folders.lock:
            info = store.load_info(run_id)
            paths = [store.folders.run_dir(run_id) / t.file for t in info.tracks]
            return [p for p in paths if p.is_file()]

    def delete(self, run_id: str) -> RunInfo:
        store = self._store
        with self.released(run_id), store.folders.lock:
            info = store.load_info(run_id)
            files = (*(t.file for t in info.tracks), RECOGNITION_FILE)
            stuck = [name for name in files if not self._unlink(run_id, name)]
            if stuck:
                msg = (
                    f"Could not delete {', '.join(stuck)} in {store.folders.run_dir(run_id)}. "
                    "Close whatever uses the file (a player?), then delete the audio again."
                )
                raise RunStoreError(msg)
            if not self._unlink(run_id, WAVE_FILE):
                logger.warning("The wave of %s could not be deleted with its audio", run_id)
            updated = info.model_copy(update={"audio_deleted": True})
            store.save_info(updated)
            return updated

    def _unlink(self, run_id: str, name: str) -> bool:
        try:
            (self._store.folders.run_dir(run_id) / name).unlink(missing_ok=True)
        except OSError:
            return False
        return True


def _remove_tree(folder: Path) -> None:
    stuck: list[str] = []
    shutil.rmtree(folder, onexc=lambda _function, path, _error: stuck.append(str(path)))
    if stuck:
        logger.warning(
            "Could not remove %s from %s; it is removed when PyScribe starts next.",
            stuck[0],
            folder,
        )


def _searchable(transcript: Transcript, info: RunInfo) -> str:
    return format_transcript(kept_transcript(transcript, info.cuts))


def existing_run(folders: RunFolders, run_id: str) -> Path:
    run_dir = folders.run_dir(run_id)
    if not run_dir.is_dir():
        msg = f"Run {run_id} no longer exists (it was deleted); nothing was saved."
        raise RunStoreError(msg)
    return run_dir


def _parse_status(text: str) -> JobStatus:
    # A newer PyScribe may add job states. The run stays visible, with a message that says why it
    # cannot be shown as it is, instead of being reported as damaged.
    try:
        return JobStatus.model_validate_json(text)
    except ValidationError as error:
        [problem, *others] = error.errors()
        unknown_state = problem["loc"] == ("state",) and problem["type"] == "enum"
        if others or not unknown_state or not isinstance(problem["input"], str):
            raise
    stored = json.loads(text)
    message = (
        f"This run's {STATUS_FILE} says {stored['state']!r}, which only a newer PyScribe knows. "
        "Update PyScribe to see it, or transcribe again to replace it."
    )
    return JobStatus.model_validate({**stored, "state": JobState.FAILED, "error": message})
