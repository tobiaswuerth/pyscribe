"""Plays test tones on Linux (SoundCard); imported only there by test_audio_devices."""

import numpy as np
import soundcard as sc

RATE = 48_000
"""PulseAudio and PipeWire resample, so any rate works."""


def play(output: str, hz: float, seconds: float) -> None:
    speaker = next((s for s in sc.all_speakers() if s.name == output), None)
    assert speaker is not None, f"no output device named {output!r}"
    t = np.arange(round(seconds * RATE)) / RATE
    with speaker.player(samplerate=RATE, channels=1) as player:
        player.play((0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32))
