# Minimal stubs for the parts of sounddevice that PyScribe uses (the package ships no types).
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

class PortAudioError(Exception): ...
class CallbackFlags: ...

type _InputCallback = Callable[[npt.NDArray[np.float32], int, Any, CallbackFlags], None]

class InputStream:
    def __init__(
        self,
        *,
        samplerate: float,
        blocksize: int,
        device: int,
        channels: int,
        dtype: str,
        callback: _InputCallback,
    ) -> None: ...
    @property
    def active(self) -> bool: ...
    def start(self) -> None: ...
    def close(self, *, ignore_errors: bool = True) -> None: ...

def query_devices() -> Sequence[dict[str, Any]]: ...
def play(
    data: npt.NDArray[np.float32], samplerate: float | None = None, *, device: int, blocking: bool
) -> None: ...
def _terminate() -> None: ...
def _initialize() -> None: ...
