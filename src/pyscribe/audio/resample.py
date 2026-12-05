"""Converting audio from the rate a device delivers to the rate its track is recorded at."""

import math

import numpy as np

from pyscribe.audio.backend import Block


class LinearResampler:
    """Linear interpolation between two rates, continuous across the blocks of one stream.

    Good enough for what is recorded here (speech, to be transcribed at 16 kHz): a stream that
    changes rate in the middle of a recording keeps its track instead of going silent.
    """

    def __init__(self, source_rate: int, target_rate: int) -> None:
        self._step = source_rate / target_rate
        """Source samples per output sample."""
        self._next = 0.0
        """Where the next output sample lies, in samples from the start of the next block."""
        self._last = np.float32(0.0)
        """The final sample of the previous block, which the first outputs interpolate from."""

    def __call__(self, block: Block) -> Block:
        if not len(block):
            return block
        # Index 0 of `joined` is the previous block's last sample, so block[i] sits at i + 1.
        joined = np.concatenate(([self._last], block))
        count = max(math.floor((len(block) - 1 - self._next) / self._step) + 1, 0)
        positions = self._next + 1 + np.arange(count) * self._step
        self._next += count * self._step - len(block)
        self._last = block[-1]
        out: Block = np.interp(positions, np.arange(len(joined)), joined).astype(np.float32)
        return out
