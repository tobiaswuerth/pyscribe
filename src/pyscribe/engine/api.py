from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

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
    stage_fraction: float | None = None


@dataclass(frozen=True, slots=True)
class Done:
    transcript: Transcript


@dataclass(frozen=True, slots=True)
class Failed:
    error: str


RUNTIME_TARGET = "pyscribe.engine.runtime:run"
"""Imported inside the engine process only."""

EngineEvent = Progress | Done | Failed


class Report(Protocol):
    """Called with a human-readable stage, the whole job's progress 0..1 and the stage's own."""

    def __call__(
        self, stage: str, fraction: float, stage_fraction: float | None = None, /
    ) -> None: ...


EngineTarget = Callable[[EngineRequest, Report], Transcript]
