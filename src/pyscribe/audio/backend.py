"""The port between the recorder and a concrete audio API."""

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np
import numpy.typing as npt

from pyscribe.domain.devices import AudioDevice

Block = npt.NDArray[np.float32]
BlockCallback = Callable[[Block, float], None]
"""Receives a mono float32 block and the monotonic time its last sample was captured."""


class InputStream(Protocol):
    @property
    def active(self) -> bool: ...

    def close(self) -> None:
        """Stop delivering blocks and release the device. Idempotent; never raises."""
        ...


class AudioBackend(Protocol):
    def list_devices(self) -> list[AudioDevice]: ...

    def open_stream(self, device: AudioDevice, on_block: BlockCallback) -> InputStream: ...


class Clock(Protocol):
    def now(self) -> float: ...


class MonotonicClock:
    def now(self) -> float:
        return time.monotonic()
