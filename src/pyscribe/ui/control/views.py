from dataclasses import dataclass, field

from pyscribe.domain.devices import RecorderState
from pyscribe.domain.jobs import FINISHED, JobStatus
from pyscribe.domain.notes import RunNotes
from pyscribe.domain.retention import Milestones
from pyscribe.domain.runs import RunInfo
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import ModelPreset
from pyscribe.ui.formatting import format_created


@dataclass(frozen=True, slots=True)
class Saved:
    info: RunInfo
    problem: str | None = None


@dataclass(frozen=True, slots=True)
class RunView:
    id: str
    info: RunInfo | None
    problem: str | None
    status: JobStatus | None
    recording: RecorderState | None
    notes: RunNotes = field(default_factory=RunNotes)
    transcribed: bool = False

    @property
    def archived(self) -> bool:
        return self.notes.archived

    @property
    def busy(self) -> bool:
        return self.recording is not None or (
            self.status is not None and self.status.state not in FINISHED
        )

    @property
    def has_audio(self) -> bool:
        return self.info is not None and not self.info.audio_deleted

    @property
    def milestones(self) -> Milestones | None:
        if self.info is None:
            return None
        summary, exported = self.notes.summary, self.notes.exported
        return Milestones(
            created=self.info.created,
            summarized=summary.created if summary is not None else None,
            exported=exported.at if exported is not None else None,
        )

    @property
    def title_is_date(self) -> bool:
        return not self.notes.title and self.info is not None

    @property
    def title(self) -> str:
        if self.notes.title:
            return self.notes.title
        return format_created(self.info.created) if self.info else self.id


@dataclass(frozen=True, slots=True)
class Setup:
    model: ModelPreset
    model_ready: bool
    speakers_ready: bool


@dataclass(frozen=True, slots=True)
class RunDetails:
    transcript: Transcript | None
    words: int
    speakers: int
    audio_bytes: int
