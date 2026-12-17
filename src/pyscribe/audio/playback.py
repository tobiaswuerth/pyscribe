import io
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from pyscribe.audio.peaks import columns, envelope
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio, AudioDecodeError, read_mixed

logger = logging.getLogger(__name__)


def _playable(paths: Sequence[Path]) -> Audio:
    audio = read_mixed(
        paths, lambda path, error: logger.warning("Not played: %s (%s)", path, error)
    )
    if not audio.size:
        msg = "The tracks hold no audio to play."
        raise AudioDecodeError(msg)
    return audio


def playback_waveform(paths: Sequence[Path], *, width: int) -> list[float]:
    audio = _playable(paths)
    return columns(np.abs(audio), width=width, span=len(audio))


def playback_envelope(paths: Sequence[Path]) -> npt.NDArray[np.float32]:
    return envelope(_playable(paths), SAMPLE_RATE)


def playback_mp3(paths: Sequence[Path]) -> bytes:
    # MP3: hours of speech stay small, and every player reads it.
    audio = _playable(paths)
    out = io.BytesIO()
    sf.write(out, audio, SAMPLE_RATE, format="MP3")
    return out.getvalue()
