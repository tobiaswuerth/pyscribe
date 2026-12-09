"""Reading the recordings: the list with each one's state, and what one of them holds."""

from pathlib import Path

from pydantic import ValidationError

from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.transcript import Transcript, format_transcript, speaker_count, word_count
from pyscribe.storage.runs import NOTES_FILE, TRANSCRIPT_JSON, RunEntry, RunStoreError
from pyscribe.ui.control.services import Services
from pyscribe.ui.control.views import RunDetails, RunView

MISSING_TRANSCRIPT = "The transcript file is missing or unreadable."
_UNREADABLE = (OSError, UnicodeDecodeError, ValidationError)


def _unreadable(name: str, folder: Path) -> RunStoreError:
    msg = f"{name} in {folder} cannot be read; fix or delete it, then try again."
    return RunStoreError(msg)


class RunReader:
    """The recordings as the window shows them, read from the save folder and the job queue."""

    def __init__(self, services: Services) -> None:
        self._s = services

    def views(self) -> list[RunView]:
        return self._views(self._s.store.listing.runs())

    def view(self, run_id: str) -> RunView | None:
        """One recording, without reading the others; None once it is gone."""
        entry = self._s.store.listing.entry(run_id)
        return None if entry is None else self._views([entry])[0]

    def _views(self, entries: list[RunEntry]) -> list[RunView]:
        statuses = self._s.jobs.watch.statuses()
        recorder = self._s.recorder.status()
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

    def transcript(self, run_id: str) -> Transcript | None:
        try:
            return self._s.store.load_transcript(run_id)
        except _UNREADABLE as error:
            raise _unreadable(TRANSCRIPT_JSON, self.run_dir(run_id)) from error

    def run_dir(self, run_id: str) -> Path:
        return self._s.store.folders.run_dir(run_id)
