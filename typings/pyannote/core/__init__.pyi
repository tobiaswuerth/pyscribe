# pyannote.core ships no types.
from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

class Segment:
    start: float
    end: float
    def __init__(self, start: float = ..., end: float = ...) -> None: ...

class Annotation:
    def __init__(self, uri: str | None = ..., modality: str | None = ...) -> None: ...
    def __setitem__(self, key: Segment, label: str) -> None: ...
    def itertracks(self, yield_label: bool = ...) -> Iterator[tuple[Segment, str | int, str]]: ...

class SlidingWindow:
    @property
    def duration(self) -> float: ...
    @property
    def step(self) -> float: ...
    def __init__(
        self, duration: float = ..., step: float = ..., start: float = ..., end: float | None = ...
    ) -> None: ...
    def __getitem__(self, i: int) -> Segment: ...

class SlidingWindowFeature:
    data: npt.NDArray[np.float64]
    sliding_window: SlidingWindow
    def __init__(
        self,
        data: npt.NDArray[np.float64],
        sliding_window: SlidingWindow,
        labels: list[str] | None = ...,
    ) -> None: ...
