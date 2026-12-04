"""Run folders: <save dir>/<YYYY-MM-DD_HH-MM-SS>/ with tracks and JSON metadata.

RunStore is the only writer of the metadata files. Its lock serialises reads and writes, because on
Windows replacing a file fails while another thread has it open.
"""

import re
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript, format_transcript
from pyscribe.storage.atomic import write_text_atomic

INFO_FILE = "recording.json"
STATUS_FILE = "transcription.json"
TRANSCRIPT_JSON = "transcript.json"
TRANSCRIPT_TXT = "transcript.txt"
NOTES_FILE = "notes.json"
"""Title and summary; written by the app only, never by the recorder."""

_STAMP_LENGTH = len("2026-11-26_09-30-00")
_RUN_ID = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(-\d+)?$")


def _sort_key(run_id: str) -> tuple[str, int]:
    """Time first, then the number that tells runs of the same second apart (-2 after the first)."""
    number = run_id[_STAMP_LENGTH + 1 :]
    return run_id[:_STAMP_LENGTH], int(number or 1)


class RunStoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RunEntry:
    id: str
    info: RunInfo | None
    problem: str | None = None
    notes: RunNotes = field(default_factory=RunNotes)


class RunStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.RLock()

    def run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            msg = f"Invalid run id {run_id!r}; expected a folder name like 2026-11-26_09-30-00."
            raise RunStoreError(msg)
        return self.root / run_id

    def create_run_dir(self, created: datetime) -> tuple[str, Path]:
        base = created.strftime("%Y-%m-%d_%H-%M-%S")
        with self._lock:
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

    def list_runs(self) -> list[RunEntry]:
        if not self.root.is_dir():
            return []
        entries = [
            self._entry(path.name)
            for path in self.root.iterdir()
            if path.is_dir() and _RUN_ID.fullmatch(path.name) and (path / INFO_FILE).exists()
        ]
        return sorted(entries, key=lambda e: _sort_key(e.id), reverse=True)

    def entry(self, run_id: str) -> RunEntry | None:
        """One run as `list_runs` lists it; None once it is gone."""
        if not _RUN_ID.fullmatch(run_id) or not (self.run_dir(run_id) / INFO_FILE).exists():
            return None
        return self._entry(run_id)

    def _entry(self, run_id: str) -> RunEntry:
        try:
            info = self.load_info(run_id)
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            problem = f"{INFO_FILE} in {self.run_dir(run_id)} cannot be read: {error}"
            return RunEntry(run_id, None, problem)
        try:
            return RunEntry(run_id, info, notes=self.load_notes(run_id))
        except (OSError, UnicodeDecodeError, ValidationError) as error:
            problem = (
                f"{NOTES_FILE} in {self.run_dir(run_id)} cannot be read ({error}); "
                "fix or delete it to keep the title and summary."
            )
            return RunEntry(run_id, info, problem)

    def save_info(self, info: RunInfo) -> None:
        self._write(info.id, INFO_FILE, info.model_dump_json(indent=2))

    def load_info(self, run_id: str) -> RunInfo:
        info = RunInfo.model_validate_json(self._read(run_id, INFO_FILE))
        return info.model_copy(update={"id": run_id})

    def save_status(self, run_id: str, status: JobStatus) -> None:
        self._write(run_id, STATUS_FILE, status.model_dump_json(indent=2))

    def load_status(self, run_id: str) -> JobStatus | None:
        if not (self.run_dir(run_id) / STATUS_FILE).exists():
            return None
        return JobStatus.model_validate_json(self._read(run_id, STATUS_FILE))

    def save_transcript(self, run_id: str, transcript: Transcript) -> None:
        with self._lock:
            self._write(run_id, TRANSCRIPT_JSON, transcript.model_dump_json(indent=2))
            self._write(run_id, TRANSCRIPT_TXT, format_transcript(transcript))

    def load_transcript(self, run_id: str) -> Transcript | None:
        if not (self.run_dir(run_id) / TRANSCRIPT_JSON).exists():
            return None
        return Transcript.model_validate_json(self._read(run_id, TRANSCRIPT_JSON))

    def save_notes(self, run_id: str, notes: RunNotes) -> None:
        self._write(run_id, NOTES_FILE, notes.model_dump_json(indent=2))

    def load_notes(self, run_id: str) -> RunNotes:
        if not (self.run_dir(run_id) / NOTES_FILE).exists():
            return RunNotes()
        return RunNotes.model_validate_json(self._read(run_id, NOTES_FILE))

    def audio_bytes(self, run_id: str) -> int:
        """Disk space taken by the run's track files."""
        with self._lock:
            info = self.load_info(run_id)
            paths = [self.run_dir(run_id) / t.file for t in info.tracks]
            return sum(p.stat().st_size for p in paths if p.exists())

    def delete_audio(self, run_id: str) -> RunInfo:
        """Delete a run's track files, keeping its metadata and transcript."""
        with self._lock:
            info = self.load_info(run_id)
            stuck = [t.file for t in info.tracks if not self._unlink(run_id, t.file)]
            if stuck:
                msg = (
                    f"Could not delete {', '.join(stuck)} in {self.run_dir(run_id)}. Close "
                    "whatever uses the file (a player?), then delete the audio again."
                )
                raise RunStoreError(msg)
            updated = info.model_copy(update={"audio_deleted": True})
            self.save_info(updated)
            return updated

    def _unlink(self, run_id: str, name: str) -> bool:
        try:
            (self.run_dir(run_id) / name).unlink(missing_ok=True)
        except OSError:
            return False
        return True

    def delete_run(self, run_id: str) -> None:
        with self._lock:
            shutil.rmtree(self.run_dir(run_id))

    def _write(self, run_id: str, name: str, text: str) -> None:
        with self._lock:
            run_dir = self.run_dir(run_id)
            if not run_dir.is_dir():
                msg = f"Run {run_id} no longer exists (it was deleted); nothing was saved."
                raise RunStoreError(msg)
            write_text_atomic(run_dir / name, text)

    def _read(self, run_id: str, name: str) -> str:
        with self._lock:
            return (self.run_dir(run_id) / name).read_text(encoding="utf-8-sig")
