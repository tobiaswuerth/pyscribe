"""Audio devices as the UI and recorder see them."""

import math
from collections.abc import Sequence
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


def distinct_ids[T](found: Sequence[tuple[AudioDevice, T]]) -> list[tuple[AudioDevice, T]]:
    """Give devices that share a kind and a name distinct ids, by numbering the later ones.

    Two identical USB microphones are listed under one name by some audio systems; without this
    only the first could ever be selected. The first keeps the plain id, so every stored choice
    of a device that has no twin keeps working.
    """
    taken: set[str] = set()
    result: list[tuple[AudioDevice, T]] = []
    for device, handle in found:
        number, candidate = 1, device
        while candidate.id in taken:
            number += 1
            name = f"{device.name} ({number})"
            candidate = device.model_copy(update={"name": name, "id": device_id(device.kind, name)})
        taken.add(candidate.id)
        result.append((candidate, handle))
    return result


def meter_level(rms: float, *, floor_db: float = -60.0) -> float:
    """Map an RMS amplitude to 0..1 on a dB scale, as level meters show it."""
    if rms <= 0.0:
        return 0.0
    db = 20.0 * math.log10(rms)
    return min(max((db - floor_db) / -floor_db, 0.0), 1.0)
