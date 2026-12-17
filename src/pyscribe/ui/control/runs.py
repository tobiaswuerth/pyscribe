import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from pyscribe.domain.file_names import INFO_FILE, NOTES_FILE, TRANSCRIPT_JSON
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import (
    Transcript,
    format_transcript,
    kept_transcript,
    speaker_count,
    word_count,
)
from pyscribe.storage.runs import RunEntry, RunStore, RunStoreError, existing_run
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.views import RunDetails, RunView

MISSING_TRANSCRIPT = "The transcript file is missing or unreadable."
_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)


def _unreadable(name: str, folder: Path) -> RunStoreError:
    msg = f"{name} in {folder} cannot be read; fix or delete it, then try again."
    return RunStoreError(msg)


def readable_info(store: RunStore, run_id: str) -> RunInfo:
    existing_run(store.folders, run_id)
    try:
        return store.load_info(run_id)
    except _UNREADABLE as error:
        raise _unreadable(INFO_FILE, store.folders.run_dir(run_id)) from error


class RunReader:
    def __init__(self, services: Services) -> None:
        self._s = services
        self._notes_lock = threading.Lock()

    def views(self) -> list[RunView]:
        return _views(self._s, self._s.store.listing.runs())

    def view(self, run_id: str) -> RunView | None:
        entry = self._s.store.listing.entry(run_id)
        return None if entry is None else _views(self._s, [entry])[0]

    def statuses(self) -> dict[str, JobStatus]:
        return self._s.jobs.watch.statuses()

    def details(self, run_id: str) -> RunDetails:
        transcript = self.transcript(run_id)
        return RunDetails(
            transcript=transcript,
            words=word_count(transcript) if transcript else 0,
            speakers=speaker_count(transcript) if transcript else 0,
            audio_bytes=self._s.store.audio.size(run_id),
        )

    def transcript_text(self, run_id: str) -> str:
        transcript = self.transcript(run_id)
        if transcript is None:
            raise RunStoreError(MISSING_TRANSCRIPT)
        return format_transcript(transcript)

    def notes(self, run_id: str) -> RunNotes:
        try:
            return self._s.store.load_notes(run_id)
        except _UNREADABLE as error:
            raise _unreadable(NOTES_FILE, self.run_dir(run_id)) from error

    def change_notes(self, run_id: str, change: Callable[[RunNotes], RunNotes]) -> RunNotes:
        # One change at a time, read to written, so that two at once (a summary and a note saved,
        # say) never drop each other's.
        with self._notes_lock:
            notes = change(self.notes(run_id))
            self._s.store.save_notes(run_id, notes)
            return notes

    def transcript(self, run_id: str) -> Transcript | None:
        """Without the lines of the parts cut away."""
        store = self._s.store
        try:
            transcript = store.load_transcript(run_id)
        except _UNREADABLE as error:
            raise _unreadable(TRANSCRIPT_JSON, self.run_dir(run_id)) from error
        if transcript is None:
            return None
        return kept_transcript(transcript, readable_info(store, run_id).cuts)

    def run_dir(self, run_id: str) -> Path:
        return self._s.store.folders.run_dir(run_id)


def _views(services: Services, entries: list[RunEntry]) -> list[RunView]:
    statuses = services.jobs.watch.statuses()
    recorder = services.recorder.status()
    return [
        RunView(
            e.id,
            e.info,
            e.problem,
            statuses.get(e.id),
            recorder.state if e.id == recorder.run_id else None,
            e.notes,
            e.transcribed,
        )
        for e in entries
    ]
