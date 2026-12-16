from dataclasses import dataclass
from typing import Literal

from pyscribe.audio.recorder import RecorderStatus
from pyscribe.domain.devices import AudioDevice


@dataclass(frozen=True, slots=True)
class DeviceNotice:
    text: str
    kind: Literal["positive", "negative", "warning"]
    timeout_ms: int
    """0 keeps the notice until the user closes it."""
    closable: bool = False


def _disconnected(name: str) -> DeviceNotice:
    text = (
        f"{name} disconnected during the recording. PyScribe keeps trying to open it again; "
        "until then its track records silence."
    )
    return DeviceNotice(text, "warning", 10000)


def _silent(name: str) -> DeviceNotice:
    text = (
        f"Nothing has played on {name} for a minute. On a call, the call may use another "
        "output of the same headset (Bluetooth hands-free): select that one too."
    )
    return DeviceNotice(text, "warning", 15000, closable=True)


class DeviceChanges:
    def __init__(self) -> None:
        self._lost: frozenset[str] = frozenset()
        self._reasons: dict[str, str] = {}
        self._error: str | None = None
        self._silent: frozenset[str] = frozenset()

    def changes(self, status: RecorderStatus, listed: list[AudioDevice]) -> list[DeviceNotice]:
        notices: list[DeviceNotice] = []
        for device in listed:
            if device.id in status.lost - self._lost:
                notices.append(_disconnected(device.name))
            elif device.id in (self._lost - status.lost) & status.devices:
                notices.append(
                    DeviceNotice(f"{device.name} is back and recorded again.", "positive", 5000)
                )
        notices.extend(
            DeviceNotice(reason, "warning", 0, closable=True)
            for device_id, reason in status.lost_reasons.items()
            if self._reasons.get(device_id) != reason
        )
        notices.extend(
            _silent(device.name) for device in listed if device.id in status.silent - self._silent
        )
        if status.error is not None and status.error != self._error:
            notices.append(DeviceNotice(status.error, "negative", 0, closable=True))
        self._lost = status.lost
        self._reasons = dict(status.lost_reasons)
        self._silent = status.silent
        self._error = status.error
        return notices
