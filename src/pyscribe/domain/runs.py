"""A run is one recording (or imported file): its tracks and metadata."""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import PurePath
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class TrackKind(StrEnum):
    INPUT = "input"
    OUTPUT = "output"
    FILE = "file"


class RecordingState(StrEnum):
    RECORDING = "recording"
    COMPLETE = "complete"
    INTERRUPTED = "interrupted"


class TrackInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    file: str
    label: str
    kind: TrackKind
    device_name: str
    sample_rate: int

    @field_validator("file")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        if PurePath(value).name != value or value in {"", ".", ".."}:
            msg = f"Track file must be a plain file name inside the run folder, got {value!r}."
            raise ValueError(msg)
        return value


class RunInfo(BaseModel):
    """Contents of recording.json in a run folder."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    id: str
    created: datetime
    duration_s: float
    state: RecordingState
    tracks: tuple[TrackInfo, ...]
    source: Literal["recording", "import"] = "recording"


_LABELS = {TrackKind.INPUT: "Mic", TrackKind.OUTPUT: "System", TrackKind.FILE: "Audio"}


def track_labels(kinds: Sequence[TrackKind]) -> list[str]:
    """Short speaker-facing labels: Mic, Mic 2, System, ... in the order given."""
    seen: Counter[TrackKind] = Counter()
    labels = []
    for kind in kinds:
        seen[kind] += 1
        suffix = "" if seen[kind] == 1 else f" {seen[kind]}"
        labels.append(_LABELS[kind] + suffix)
    return labels
