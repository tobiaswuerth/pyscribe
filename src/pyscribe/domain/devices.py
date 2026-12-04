"""Audio devices as the UI and recorder see them."""

import math
from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class DeviceKind(StrEnum):
    INPUT = "input"
    """Microphones and line inputs."""
    OUTPUT = "output"
    """Speakers and headphones, recorded from what they play (loopback or monitor source)."""


class RecorderState(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"


class AudioDevice(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    """Stable across restarts and re-plugging: kind plus the device name, never the index."""
    name: str
    kind: DeviceKind
    sample_rate: int
    channels: int


def device_id(kind: DeviceKind, name: str) -> str:
    return f"{kind}:{name}"


def meter_level(rms: float, *, floor_db: float = -60.0) -> float:
    """Map an RMS amplitude to 0..1 on a dB scale, as level meters show it."""
    if rms <= 0.0:
        return 0.0
    db = 20.0 * math.log10(rms)
    return min(max((db - floor_db) / -floor_db, 0.0), 1.0)
