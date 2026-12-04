"""Live levels for every device, whether it is being recorded or not.

The monitor holds its own shared-mode stream per device (WASAPI allows several), so meters keep
moving while the recorder opens and closes its streams. Nothing it hears is stored.
"""

import logging
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from pyscribe.audio.backend import (
    RECONNECT_EVERY_S,
    AudioBackend,
    Block,
    Clock,
    InputStream,
    MonotonicClock,
)
from pyscribe.domain.devices import AudioDevice, meter_level

WINDOW_S = 0.3
"""A meter shows the loudest block of this last moment, so it neither flickers nor sticks."""
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _Meter:
    device: AudioDevice
    opened_at: float
    """Monotonic time of the last attempt to open the device."""
    stream: InputStream | None = None
    problem: str | None = None
    recent: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=64))


class LevelMonitor:
    def __init__(self, backend: AudioBackend, clock: Clock | None = None) -> None:
        self._backend = backend
        self._clock = clock or MonotonicClock()
        self._lock = threading.Lock()
        """Guards the meters; held only briefly, because audio callbacks take it too."""
        self._watching = threading.Lock()
        """Serialises `watch`, so a stream being opened is never dropped by a concurrent call."""
        self._meters: dict[str, _Meter] = {}

    def watch(self, devices: Sequence[AudioDevice]) -> None:
        """Meter exactly these devices from now on."""
        wanted = {d.id: d for d in devices}
        with self._watching:
            with self._lock:
                stale = [i for i in self._meters if i not in wanted]
                closing = [self._meters.pop(i) for i in stale]
            for meter in closing:
                if meter.stream is not None:
                    meter.stream.close()
            for device in devices:
                with self._lock:
                    if device.id in self._meters:
                        continue
                    meter = self._meters[device.id] = _Meter(device, self._clock.now())
                self._open(meter)

    def revive(self) -> None:
        """Open again, at most every RECONNECT_EVERY_S, the meters whose stream stopped."""
        now = self._clock.now()
        with self._watching:
            with self._lock:
                due = [
                    m
                    for m in self._meters.values()
                    if (m.stream is None or not m.stream.active)
                    and now - m.opened_at >= RECONNECT_EVERY_S
                ]
            for meter in due:
                meter.opened_at = now
                if meter.stream is not None:
                    meter.stream.close()
                self._open(meter)

    def _open(self, meter: _Meter) -> None:
        try:
            meter.stream = self._backend.open_stream(meter.device, _Listener(meter, self._lock))
        except OSError as error:
            logger.warning("Cannot meter %s: %s", meter.device.name, error)
            meter.stream, meter.problem = None, str(error)
        else:
            meter.problem = None

    def close(self) -> None:
        self.watch([])

    def levels(self) -> dict[str, float]:
        since = self._clock.now() - WINDOW_S
        with self._lock:
            return {
                device_id: meter_level(max((r for t, r in meter.recent if t >= since), default=0))
                for device_id, meter in self._meters.items()
            }

    def problems(self) -> dict[str, str]:
        with self._lock:
            return {i: m.problem for i, m in self._meters.items() if m.problem is not None}


class _Listener:
    """Stream callback: only computes an RMS value, so it never slows the audio thread."""

    def __init__(self, meter: _Meter, lock: threading.Lock) -> None:
        self._meter = meter
        self._lock = lock

    def __call__(self, block: Block, captured_at: float) -> None:
        rms = float(np.sqrt(np.mean(np.square(block)))) if len(block) else 0.0
        with self._lock:
            self._meter.recent.append((captured_at, rms))
