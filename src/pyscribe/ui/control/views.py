"""What the controller tells the window about recordings and the transcription setup."""

from dataclasses import dataclass, field

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import FINISHED, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import ModelPreset
from pyscribe.ui.formatting import format_created


@dataclass(frozen=True, slots=True)
class Saved:
    """A recording or an imported file that is stored, and whether its transcription was queued."""

    info: RunInfo
    problem: str | None = None
    """Why the transcription was not queued and what to fix, else None."""


@dataclass(frozen=True, slots=True)
class RunView:
    id: str
    info: RunInfo | None
    problem: str | None
    status: JobStatus | None
    recording: RecorderState | None
    """The recorder's state while it records this entry, else None."""
    notes: RunNotes = field(default_factory=RunNotes)
    transcribed: bool = False

    @property
    def archived(self) -> bool:
        return self.notes.archived

    @property
    def busy(self) -> bool:
        """Being recorded, or its transcription is queued or running."""
        return self.recording is not None or (
            self.status is not None and self.status.state not in FINISHED
        )

    @property
    def has_audio(self) -> bool:
        return self.info is not None and not self.info.audio_deleted

    @property
    def title_is_date(self) -> bool:
        """The entry has no title of its own, so its date stands in for it."""
        return not self.notes.title and self.info is not None

    @property
    def title(self) -> str:
        if self.notes.title:
            return self.notes.title
        return format_created(self.info.created) if self.info else self.id


@dataclass(frozen=True, slots=True)
class Setup:
    """What a local transcription still needs before it can run."""

    model: ModelPreset
    model_ready: bool
    """The model's files are downloaded or held by a worker (else a run downloads them)."""
    speakers_ready: bool
    """Speaker separation is off, runs on a worker, or a Hugging Face token is stored."""


@dataclass(frozen=True, slots=True)
class RunDetails:
    transcript: Transcript | None
    words: int
    speakers: int
    audio_bytes: int
