import io
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from pyscribe.audio.export import BLOCK_S, mixed_blocks
from pyscribe.audio.peaks import envelope
from pyscribe.engine.audio_io import (
    SAMPLE_RATE,
    Audio,
    AudioDecodeError,
    HaltedError,
    read_mixed,
)

logger = logging.getLogger(__name__)


def _not_played(path: Path, error: AudioDecodeError) -> None:
    logger.warning("Not played: %s (%s)", path, error)


def playback_envelope(
    paths: Sequence[Path], *, halted: Callable[[], bool]
) -> npt.NDArray[np.float32]:
    # Mixed a block at a time: an hours-long recording would need hundreds of MB at once.
    blocks: list[Audio] = []
    for block in mixed_blocks(paths, rate=SAMPLE_RATE, skipped=_not_played):
        if halted():
            raise HaltedError
        blocks.append(envelope(block, SAMPLE_RATE))
    if not blocks:
        msg = "The tracks hold no audio to play."
        raise AudioDecodeError(msg)
    return np.concatenate(blocks)


def playback_mp3(paths: Sequence[Path], *, halted: Callable[[], bool]) -> bytes:
    # MP3: hours of speech stay small, and every player reads it.
    audio = read_mixed(paths, _not_played, halted=halted)
    if not audio.size:
        msg = "The tracks hold no audio to play."
        raise AudioDecodeError(msg)
    out = io.BytesIO()
    with sf.SoundFile(out, "w", samplerate=SAMPLE_RATE, channels=1, format="MP3") as sound:
        for start in range(0, len(audio), BLOCK_S * SAMPLE_RATE):
            if halted():
                raise HaltedError
            sound.write(audio[start : start + BLOCK_S * SAMPLE_RATE])
    return out.getvalue()
