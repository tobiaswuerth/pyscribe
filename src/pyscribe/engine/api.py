from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from pyscribe.domain.cuts import Cut
from pyscribe.domain.transcript import Transcript, Word
from pyscribe.domain.transcription import TranscriptionOptions


class EngineRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tracks: tuple[str, ...] = Field(min_length=1)
    """They are mixed into one before transcription."""
    options: TranscriptionOptions
    apple_gpu: bool = False
    recognized: tuple[Word, ...] | None = None
    """Words recognized in these tracks by an earlier run with the same model and language."""
    cuts: tuple[Cut, ...] = ()


@dataclass(frozen=True, slots=True)
class Progress:
    stage: str
    fraction: float
    stage_fraction: float | None = None


@dataclass(frozen=True, slots=True)
class Recognized:
    words: tuple[Word, ...]


@dataclass(frozen=True, slots=True)
class Done:
    transcript: Transcript


@dataclass(frozen=True, slots=True)
class Failed:
    error: str
    trace: str = field(default="", compare=False)


RUNTIME_TARGET = "pyscribe.engine.runtime:run"
"""Imported inside the engine process only."""

EngineEvent = Progress | Recognized | Done | Failed


class Report(Protocol):
    """Called with a human-readable stage, the whole job's progress 0..1 and the stage's own."""

    def __call__(
        self, stage: str, fraction: float, stage_fraction: float | None = None, /
    ) -> None: ...


Keep = Callable[[Sequence[Word]], None]
"""Called with the words recognized, before the speakers are looked for."""
EngineTarget = Callable[[EngineRequest, Report, Keep], Transcript]
