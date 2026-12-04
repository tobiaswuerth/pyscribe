"""Live levels for every device, whether it is being recorded or not.

The monitor holds its own shared-mode stream per device (WASAPI allows several), so meters keep
moving while the recorder opens and closes its streams. Nothing it hears is stored.

Opening a device can take seconds, so streams are opened without holding the lock that `levels`
and `problems` need, and `revive`, which the UI calls on every tick, never waits for one.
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
    relisted,
)
from pyscribe.domain.devices import AudioDevice, meter_level

WINDOW_S = 0.3
"""A meter shows the loudest block of this last moment, so it neither flickers nor sticks."""
REVIVE_WAIT_S = 0.1
"""How long `revive` waits for the devices it reopens before it leaves them to finish alone."""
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
                self._open(meter, device)

    def revive(self) -> None:
        """Open again, at most every RECONNECT_EVERY_S, the meters whose stream stopped.

        The reopening runs on its own thread; this waits briefly for it, so a device that opens
        at once is metering when it returns, and a slow one does not stall the caller.
        """
        now = self._clock.now()
        with self._lock:
            due = [
                m
                for m in self._meters.values()
                if (m.stream is None or not m.stream.active)
                and now - m.opened_at >= RECONNECT_EVERY_S
            ]
            if not due:
                return
            for meter in due:
                meter.opened_at = now
            reviver = threading.Thread(
                target=self._reopen, args=(due,), name="meter-revive", daemon=True
            )
            reviver.start()
        reviver.join(REVIVE_WAIT_S)

    def _reopen(self, meters: list[_Meter]) -> None:
        for meter in meters:
            if meter.stream is not None:
                meter.stream.close()
            self._open(meter, relisted(self._backend, meter.device))

    def _open(self, meter: _Meter, device: AudioDevice) -> None:
        """Open the device, then hand the stream to the meter, unless it was dropped meanwhile."""
        try:
            stream = self._backend.open_stream(device, _Listener(meter, self._lock))
        except OSError as error:
            self._report(meter, str(error))
            return
        with self._lock:
            current = self._meters.get(meter.device.id) is meter
            if current:
                meter.stream, meter.problem, meter.device = stream, None, device
        if not current:
            stream.close()

    def _report(self, meter: _Meter, problem: str) -> None:
        with self._lock:
            changed = meter.problem != problem
            meter.stream, meter.problem = None, problem
        if changed:
            logger.warning("Cannot meter %s: %s", meter.device.name, problem)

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
            return {i: p for i, m in self._meters.items() if (p := m.problem) is not None}


class _Listener:
    """Stream callback: only computes an RMS value, so it never slows the audio thread."""

    def __init__(self, meter: _Meter, lock: threading.Lock) -> None:
        self._meter = meter
        self._lock = lock

    def __call__(self, block: Block, captured_at: float) -> None:
        rms = float(np.sqrt(np.mean(np.square(block)))) if len(block) else 0.0
        with self._lock:
            self._meter.recent.append((captured_at, rms))
