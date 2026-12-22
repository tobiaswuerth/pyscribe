"""Silence is counted as it is written, so the lanes of a recording line up as its tracks do.

A tenth starts at its own sample, counted from the start, so a rate of no whole tenth (44.1 kHz)
does not drift. Four bytes per tenth make 1.2 MB for an eight-hour track.
"""

import math
from array import array
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from pyscribe.audio.backend import Block

PEAKS_PER_SECOND = 10
ENVELOPE_PER_SECOND = 100
"""Fine enough to edit at a tenth of a second; 1.4 MB for an hour of audio."""
_LEVELS = 255


class Peaks:
    def __init__(self, sample_rate: int) -> None:
        self._rate = sample_rate
        self._done = array("f")
        self._written = 0
        self._tenth_peak = 0.0

    def _start(self, tenth: int) -> int:
        return tenth * self._rate // PEAKS_PER_SECOND

    def _tenth(self, sample: int) -> int:
        return ((sample + 1) * PEAKS_PER_SECOND - 1) // self._rate

    def add(self, frames: Block) -> None:
        if not len(frames):
            return
        loud = np.minimum(np.abs(np.nan_to_num(frames)), 1.0)
        first, end = len(self._done), self._written + len(frames)
        last = self._tenth(end - 1)
        cuts = [0, *(self._start(tenth) - self._written for tenth in range(first + 1, last + 1))]
        maxima = np.maximum.reduceat(loud, cuts).tolist()
        maxima[0] = max(maxima[0], self._tenth_peak)
        self._done.extend(maxima[:-1])
        self._tenth_peak = maxima[-1]
        self._written = end
        if end == self._start(last + 1):
            self._done.append(self._tenth_peak)
            self._tenth_peak = 0.0

    @property
    def count(self) -> int:
        """How many tenths have samples: the full ones, and the one being written."""
        return len(self._done) + (self._written > self._start(len(self._done)))

    def columns(self, *, width: int, span: int) -> list[float]:
        done = np.frombuffer(self._done, dtype=np.float32)
        if self.count > len(done):
            done = np.append(done, np.float32(self._tenth_peak))
        return columns(done, width=width, span=span)


def columns(
    values: Sequence[float] | npt.NDArray[np.float32], *, width: int, span: int
) -> list[float]:
    # The columns stand for `span` peaks, or all of them once there are more: a recording shorter
    # than the span fills its lane from the left; a longer one is drawn whole.
    if not len(values):
        return []
    scale = max(span, len(values))
    count = -(-len(values) * width // scale)
    starts = [column * scale // width for column in range(count)]
    loudest = np.maximum.reduceat(np.asarray(values), starts)
    return [float(value) for value in loudest]


def envelope(audio: npt.NDArray[np.float32], sample_rate: int) -> npt.NDArray[np.float32]:
    step = sample_rate // ENVELOPE_PER_SECOND
    return np.maximum.reduceat(np.abs(audio), np.arange(0, len(audio), step)).astype(np.float32)


def packed(shape: npt.NDArray[np.float32]) -> tuple[float, bytes]:
    loudest = float(shape.max(initial=0.0))
    levels = np.rint(shape / loudest * _LEVELS) if loudest else shape
    return loudest, levels.astype(np.uint8).tobytes()


def unpacked(loudest: float, peaks: bytes) -> npt.NDArray[np.float32]:
    levels = np.frombuffer(peaks, dtype=np.uint8).astype(np.float32)
    return levels / np.float32(_LEVELS) * np.float32(loudest)


def view_columns(
    shape: npt.NDArray[np.float32], start_s: float, end_s: float, *, width: int
) -> list[float]:
    first = math.floor(start_s * ENVELOPE_PER_SECOND)
    wanted = max(1, math.ceil(end_s * ENVELOPE_PER_SECOND) - first)
    return columns(shape[first : first + wanted], width=width, span=wanted)
