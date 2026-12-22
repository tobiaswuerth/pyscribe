import numpy as np

from pyscribe.audio.backend import Block


class LinearResampler:
    # Good enough for what is recorded here (speech, to be transcribed at 16 kHz): a stream that
    # changes rate in the middle of a recording keeps its track instead of going silent.

    def __init__(self, source_rate: int, target_rate: int) -> None:
        self._source_rate = source_rate
        self._target_rate = target_rate
        self._next_output = 0
        self._last_of_previous_block = np.float32(0.0)

    def __call__(self, block: Block) -> Block:
        if not len(block):
            return block
        # Index 0 of `joined` is the previous block's last sample, so block[i] sits at i + 1.
        joined = np.concatenate(([self._last_of_previous_block], block))
        # Counted in whole target_rate-ths of a sample: rounded fractions would lose or double a
        # sample where two blocks meet.
        reach = (len(block) - 1) * self._target_rate - self._next_output
        count = reach // self._source_rate + 1
        positions = 1 + (self._next_output + np.arange(count) * self._source_rate) / (
            self._target_rate
        )
        self._next_output += count * self._source_rate - len(block) * self._target_rate
        self._last_of_previous_block = block[-1]
        out: Block = np.interp(positions, np.arange(len(joined)), joined).astype(np.float32)
        return out
