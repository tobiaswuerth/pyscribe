# Minimal stubs for the parts of python-soundfile that PyScribe uses (the package ships no types).
from os import PathLike
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt

type _File = str | PathLike[str]

class SoundFile:
    def __init__(
        self,
        file: _File,
        mode: str = ...,
        samplerate: int | None = ...,
        channels: int | None = ...,
        subtype: str | None = ...,
        endian: str | None = ...,
        format: str | None = ...,
    ) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self, t: type[BaseException] | None, v: BaseException | None, tb: TracebackType | None
    ) -> None: ...
    def write(self, data: npt.ArrayLike) -> None: ...
    def flush(self) -> None: ...
    def close(self) -> None: ...

def write(
    file: _File,
    data: npt.ArrayLike,
    samplerate: int,
    subtype: str | None = ...,
    endian: str | None = ...,
    format: str | None = ...,
) -> None: ...
def read(
    file: _File, frames: int = ..., start: int = ..., stop: int | None = ..., dtype: str = ...
) -> tuple[npt.NDArray[np.float64 | np.float32 | np.int32 | np.int16], int]: ...
