from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import TranscriptionOptions


class EngineRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tracks: tuple[str, ...] = Field(min_length=1)
    """They are mixed into one before transcription."""
    options: TranscriptionOptions
    apple_gpu: bool = False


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
"""Imported inside the engine process only."""

EngineEvent = Progress | Done | Failed
Report = Callable[[str, float], None]
"""Called with a human-readable stage and overall progress 0..1."""
EngineTarget = Callable[[EngineRequest, Report], Transcript]
