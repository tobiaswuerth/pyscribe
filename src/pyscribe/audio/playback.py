import io
import logging
from collections.abc import Sequence
from pathlib import Path

import soundfile as sf

from pyscribe.engine.audio_io import SAMPLE_RATE, AudioDecodeError, read_mixed

logger = logging.getLogger(__name__)


def playback_mp3(paths: Sequence[Path]) -> bytes:
    # MP3: hours of speech stay small, and every player reads it.
    audio = read_mixed(
        paths, lambda path, error: logger.warning("Not played: %s (%s)", path, error)
    )
    if not audio.size:
        msg = "The tracks hold no audio to play."
        raise AudioDecodeError(msg)
    out = io.BytesIO()
    sf.write(out, audio, SAMPLE_RATE, format="MP3")
    return out.getvalue()
