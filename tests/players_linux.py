"""Plays test tones on Linux (SoundCard); imported only there by test_audio_devices."""

import numpy as np
import numpy.typing as npt
import soundcard as sc


def play(tone: npt.NDArray[np.float32], rate: int, output: str) -> None:
    speaker = next((s for s in sc.all_speakers() if s.name == output), None)
    assert speaker is not None, f"no output device named {output!r}"
    with speaker.player(samplerate=rate, channels=1) as player:
        player.play(tone)
