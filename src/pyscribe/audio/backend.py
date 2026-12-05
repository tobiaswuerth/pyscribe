"""The port between the recorder and a concrete audio API."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pyscribe.domain.devices import AudioDevice

Block = npt.NDArray[np.float32]
BlockCallback = Callable[[Block, float], None]
"""Receives a mono float32 block and the monotonic time its last sample was captured."""
RECONNECT_EVERY_S = 2.0
"""How often a device whose stream died is opened again (headset dongles, for instance,
re-enumerate when a call starts). A recording continues the device's track once it is back."""


class InputStream(Protocol):
    @property
    def active(self) -> bool: ...

    def close(self) -> None:
        """Stop delivering blocks and release the device. Idempotent; never raises."""
        ...


class AudioBackend(Protocol):
    """Listing and opening raise OSError, and only OSError, when the audio API fails."""

    def list_devices(self) -> list[AudioDevice]: ...

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> InputStream: ...


class Clock(Protocol):
    def now(self) -> float: ...


class MonotonicClock:
    def now(self) -> float:
        # time.monotonic ticks every 15.6 ms on Windows: too coarse to stamp 20 ms audio blocks.
        return time.perf_counter()


@contextmanager
def device_errors(what: str) -> Iterator[None]:
    """Report any failure of an audio library as an OSError that says what was attempted.

    The libraries do not agree on their exception types (SoundCard raises RuntimeError and
    AssertionError when the sound server restarts, PortAudio its own error), but callers
    handle unavailable devices alone, and a stray exception would end a whole recording.
    """
    try:
        yield
    except OSError:
        raise
    except Exception as error:
        msg = f"{what}: {error}"
        raise OSError(msg) from error


def listed_now(backend: AudioBackend, device: AudioDevice) -> AudioDevice | None:
    """Return the device as the backend lists it now (same id), or None if it is not listed."""
    try:
        listed = backend.list_devices()
    except OSError:
        return None
    return next((d for d in listed if d.id == device.id), None)


def relisted(backend: AudioBackend, device: AudioDevice) -> AudioDevice:
    """Return the device as the backend lists it now, for opening it again.

    A device that came back may have changed its rate or channels; one that is not listed (or a
    listing that fails) leaves the known description, and opening it reports what is wrong.
    """
    return listed_now(backend, device) or device
