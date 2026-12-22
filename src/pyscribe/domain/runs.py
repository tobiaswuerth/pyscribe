import math
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, field_validator

from pyscribe.domain.cuts import Cuts
from pyscribe.domain.file_names import track_name_problem
from pyscribe.domain.formats import STORED, StoredText, StoredTime


class TrackKind(StrEnum):
    INPUT = "input"
    OUTPUT = "output"
    FILE = "file"


class RecordingState(StrEnum):
    RECORDING = "recording"
    COMPLETE = "complete"
    INTERRUPTED = "interrupted"


class TrackInfo(BaseModel):
    model_config = STORED

    file: str
    label: str
    kind: TrackKind
    device_name: StoredText
    sample_rate: int

    @field_validator("file")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        if (problem := track_name_problem(value)) is not None:
            raise ValueError(problem)
        return value


class RunInfo(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    id: str
    created: StoredTime
    duration_s: float
    state: RecordingState
    tracks: tuple[TrackInfo, ...]
    source: Literal["recording", "import"] = "recording"
    audio_deleted: bool = False
    """To save space; the transcript was kept."""
    cuts: Cuts = ()

    @field_validator("duration_s")
    @classmethod
    def _a_length(cls, seconds: float) -> float:
        if not math.isfinite(seconds) or seconds < 0:
            msg = "A recording's length is a number of seconds from 0."
            raise ValueError(msg)
        return seconds


_LABELS = {TrackKind.INPUT: "Mic", TrackKind.OUTPUT: "System", TrackKind.FILE: "Audio"}


def track_labels(kinds: Sequence[TrackKind]) -> list[str]:
    seen: Counter[TrackKind] = Counter()
    labels = []
    for kind in kinds:
        seen[kind] += 1
        suffix = "" if seen[kind] == 1 else f" {seen[kind]}"
        labels.append(_LABELS[kind] + suffix)
    return labels
