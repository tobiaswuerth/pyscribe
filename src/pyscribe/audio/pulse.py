"""Linux microphones and speakers through PulseAudio or PipeWire (via SoundCard).

The sound server mixes streams, so other apps keep using a device while PyScribe records it.
Speakers are recorded from their monitor source.
"""

import logging
import threading
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import soundcard as sc

from pyscribe.audio.backend import BlockCallback, Clock, MonotonicClock, device_errors
from pyscribe.audio.mixdown import downmix
from pyscribe.domain.devices import AudioDevice, DeviceKind, device_id, distinct_ids

SAMPLE_RATE = 48_000
"""The sound server resamples every device to this rate."""
_BLOCK_FRAMES = SAMPLE_RATE // 50
_MONITOR_PREFIX = "Monitor of "
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PulseTimeouts:
    """How long a source may take to start reading, and to stop."""

    open_s: float = 5.0
    close_s: float = 3.0


class _Recorder(Protocol):
    def record(self, numframes: int) -> npt.NDArray[np.float32]: ...


class _Source(Protocol):
    """A SoundCard microphone or speaker monitor (its class is private)."""

    @property
    def name(self) -> str: ...
    @property
    def channels(self) -> int: ...
    @property
    def isloopback(self) -> bool: ...
    def recorder(
        self, samplerate: int, channels: int, blocksize: int
    ) -> AbstractContextManager[_Recorder]: ...


class PulseStream:
    """Reads one source on its own thread; SoundCard only offers blocking reads."""

    def __init__(
        self,
        source: _Source,
        channels: int,
        on_block: BlockCallback,
        clock: Clock,
        timeouts: PulseTimeouts,
    ) -> None:
        self._source = source
        self._timeouts = timeouts
        self._channels = channels
        self._on_block = on_block
        self._clock = clock
        self._stop = threading.Event()
        self._opened = threading.Event()
        self._error: str | None = None
        self._thread = threading.Thread(target=self._read, name=f"pulse:{source.name}", daemon=True)

    def start(self) -> None:
        self._thread.start()
        if not self._opened.wait(self._timeouts.open_s):
            self.close()
            msg = f"{self._source.name} did not start within {self._timeouts.open_s:.0f} s."
            raise OSError(msg)
        if self._error is not None:
            raise OSError(self._error)

    @property
    def active(self) -> bool:
        return self._thread.is_alive() and not self._stop.is_set()

    def close(self) -> None:
        """Stop reading. Never raises; a read blocked in the sound server is left to time out."""
        self._stop.set()
        if self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(self._timeouts.close_s)

    def _read(self) -> None:
        try:
            with self._source.recorder(
                samplerate=SAMPLE_RATE, channels=self._channels, blocksize=_BLOCK_FRAMES
            ) as recorder:
                self._opened.set()
                while not self._stop.is_set():
                    data = recorder.record(numframes=_BLOCK_FRAMES)
                    self._on_block(downmix(data), self._clock.now())
        except Exception as error:
            # SoundCard reports sound-server failures as RuntimeError or AssertionError.
            logger.exception("Recording from %s stopped", self._source.name)
            self._error = f"{self._source.name}: {error}"
        finally:
            self._opened.set()


class PulseBackend:
    def __init__(
        self, clock: Clock | None = None, timeouts: PulseTimeouts = PulseTimeouts()
    ) -> None:
        self._clock = clock or MonotonicClock()
        self._timeouts = timeouts

    def list_devices(self) -> list[AudioDevice]:
        with device_errors("Cannot list the audio devices"):
            return [device for device, _ in _scan()]

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> PulseStream:
        with device_errors(f"Cannot open {device.name!r}"):
            source = next((s for d, s in _scan() if d.id == device.id), None)
        if source is None:
            msg = f"Audio device {device.name!r} is no longer available. Refresh the device list."
            raise OSError(msg)
        stream = PulseStream(source, device.channels, on_block, self._clock, self._timeouts)
        stream.start()
        return stream


def _scan() -> list[tuple[AudioDevice, _Source]]:
    found: list[tuple[AudioDevice, _Source]] = []
    for source in sc.all_microphones(include_loopback=True):
        kind = DeviceKind.OUTPUT if source.isloopback else DeviceKind.INPUT
        name = source.name.removeprefix(_MONITOR_PREFIX) if source.isloopback else source.name
        device = AudioDevice(
            id=device_id(kind, name),
            name=name,
            kind=kind,
            sample_rate=SAMPLE_RATE,
            channels=int(source.channels),
        )
        found.append((device, source))
    return distinct_ids(found)
