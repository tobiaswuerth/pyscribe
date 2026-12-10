import numpy as np
import numpy.typing as npt

from pyscribe.audio.backend import Block

STEREO = 2


def downmix(frames: npt.NDArray[np.float32]) -> Block:
    # A driver glitch can deliver NaN, infinity or values far past full scale, whose squares would
    # turn the whole block into NaN; the level meters read them as silence and full scale, and so
    # does the mix.
    frames = np.clip(np.nan_to_num(frames, nan=0.0), -1.0, 1.0)
    # Mono and stereo are averaged, the usual fold-down. With more channels an average would record
    # a microphone on one input of an 8-channel interface 18 dB down, so there each channel is
    # weighted by its loudness in the block: a signal on one channel keeps its level (silent inputs
    # weigh nothing), and channels carrying the same signal give that signal, not the sum. The
    # weights add up to one, so the mix cannot clip, but in float32 their sum can be a rounding
    # step above one. Stereo is not weighted, because the weights change from block to block as
    # sound pans, which would be heard as a wavering level.
    loudness = np.sqrt(np.einsum("ij,ij->j", frames, frames))
    total = loudness.sum()
    if frames.shape[1] <= STEREO or total == 0:  # also: a silent block has no weights
        return frames.mean(axis=1, dtype=np.float32)
    mono: Block = np.clip(frames @ (loudness / total), -1.0, 1.0)
    return mono
