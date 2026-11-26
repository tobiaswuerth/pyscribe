"""Messages between the app (or worker) and the engine process."""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions


class EngineRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tracks: tuple[str, ...] = Field(min_length=1)
    """Paths of the audio files of one recording; they are mixed into one before transcription."""
    options: TranscriptionOptions


@dataclass(frozen=True, slots=True)
class Progress:
    stage: str
    fraction: float


@dataclass(frozen=True, slots=True)
class Done:
    transcript: Transcript


@dataclass(frozen=True, slots=True)
class Failed:
    error: str


RUNTIME_TARGET = "pyscribe.engine.runtime:run"
"""The real engine, imported by dotted path inside the engine process only."""

EngineEvent = Progress | Done | Failed
Report = Callable[[str, float], None]
"""Called with a human-readable stage and overall progress 0..1."""
EngineTarget = Callable[[EngineRequest, Report], Transcript]
