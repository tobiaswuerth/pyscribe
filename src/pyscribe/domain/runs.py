from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from enum import StrEnum
from pathlib import PurePath
from typing import Literal

from pydantic import BaseModel, field_validator

from pyscribe.domain.formats import STORED


class TrackKind(StrEnum):
    INPUT = "input"
    OUTPUT = "output"
    FILE = "file"


class RecordingState(StrEnum):
    RECORDING = "recording"
    COMPLETE = "complete"
    INTERRUPTED = "interrupted"


_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{device}{n}" for device in ("COM", "LPT") for n in range(10)}
)


def _is_windows_special(name: str) -> bool:
    stem = name.split(".", 1)[0].rstrip(" ")
    return ":" in name or stem.upper() in _WINDOWS_DEVICES or name.endswith((".", " "))


class TrackInfo(BaseModel):
    model_config = STORED

    file: str
    label: str
    kind: TrackKind
    device_name: str
    sample_rate: int

    @field_validator("file")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        if _is_windows_special(value):
            msg = (
                f"Track file {value!r} is a Windows device name or stream, not a file in the run "
                "folder; use a name like 01-mic.flac."
            )
            raise ValueError(msg)
        if PurePath(value).name != value or value in {"", ".", ".."}:
            msg = f"Track file must be a plain file name inside the run folder, got {value!r}."
            raise ValueError(msg)
        return value


class RunInfo(BaseModel):
    model_config = STORED

    version: Literal[1] = 1
    id: str
    created: datetime
    duration_s: float
    state: RecordingState
    tracks: tuple[TrackInfo, ...]
    source: Literal["recording", "import"] = "recording"
    audio_deleted: bool = False
    """To save space; the transcript was kept."""


_LABELS = {TrackKind.INPUT: "Mic", TrackKind.OUTPUT: "System", TrackKind.FILE: "Audio"}


def track_labels(kinds: Sequence[TrackKind]) -> list[str]:
    seen: Counter[TrackKind] = Counter()
    labels = []
    for kind in kinds:
        seen[kind] += 1
        suffix = "" if seen[kind] == 1 else f" {seen[kind]}"
        labels.append(_LABELS[kind] + suffix)
    return labels
