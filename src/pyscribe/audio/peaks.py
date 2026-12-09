"""A track's loudness over the recording, as its lane shows it while it records.

The loudest sample of every tenth of a second of the track is kept, of the audio and the silence
as they are written, so the lanes of a recording line up as its tracks do. A tenth starts at its
own sample, counted from the start, so a rate of no whole tenth (44.1 kHz) does not drift. Four
bytes per tenth make 1.2 MB for an eight-hour track.
"""

from array import array
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from pyscribe.audio.backend import Block

PEAKS_PER_SECOND = 10


class Peaks:
    """The peaks of one track: every full tenth of a second, and the one being written."""

    def __init__(self, sample_rate: int) -> None:
        self._rate = sample_rate
        self._done = array("f")
        self._written = 0
        """Samples taken in so far."""
        self._loudest = 0.0
        """The peak of the tenth being written, so far."""

    def _start(self, tenth: int) -> int:
        """Return the first sample of a tenth of a second."""
        return tenth * self._rate // PEAKS_PER_SECOND

    def _tenth(self, sample: int) -> int:
        """Return the tenth of a second a sample is in."""
        return ((sample + 1) * PEAKS_PER_SECOND - 1) // self._rate

    def add(self, frames: Block) -> None:
        """Take in samples as they are written, in blocks of any length.

        NaN counts as silence and a sample beyond full scale as full scale.
        """
        if not len(frames):
            return
        loud = np.minimum(np.abs(np.nan_to_num(frames)), 1.0)
        first, end = len(self._done), self._written + len(frames)
        last = self._tenth(end - 1)
        cuts = [0, *(self._start(tenth) - self._written for tenth in range(first + 1, last + 1))]
        maxima = np.maximum.reduceat(loud, cuts).tolist()
        maxima[0] = max(maxima[0], self._loudest)
        self._done.extend(maxima[:-1])
        self._loudest = maxima[-1]
        self._written = end
        if end == self._start(last + 1):  # the block ends with its tenth
            self._done.append(self._loudest)
            self._loudest = 0.0

    @property
    def count(self) -> int:
        """How many tenths have samples: the full ones, and the one being written."""
        return len(self._done) + (self._written > self._start(len(self._done)))

    def columns(self, *, width: int, span: int) -> list[float]:
        """Fold the peaks into lane columns; see `columns`."""
        done = np.frombuffer(self._done, dtype=np.float32)
        if self.count > len(done):
            done = np.append(done, np.float32(self._loudest))
        return columns(done, width=width, span=span)


def columns(
    values: Sequence[float] | npt.NDArray[np.float32], *, width: int, span: int
) -> list[float]:
    """Fold peaks into at most `width` columns, each the loudest of the peaks it stands for.

    The columns stand for `span` peaks, or all of them once there are more: a recording shorter
    than the span fills its lane from the left; a longer one is drawn whole.
    """
    if not len(values):
        return []
    scale = max(span, len(values))
    count = -(-len(values) * width // scale)
    starts = [column * scale // width for column in range(count)]
    loudest = np.maximum.reduceat(np.asarray(values), starts)
    return [float(value) for value in loudest]
