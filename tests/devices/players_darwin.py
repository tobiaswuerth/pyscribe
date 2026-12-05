"""Plays test tones on macOS (sounddevice); imported only there by test_audio_devices."""

import numpy as np
import sounddevice as sd


def play(output: str, hz: float, seconds: float) -> None:
    """Play a tone at the output's own sample rate, so the device's rate stays as it is.

    Called in a process of its own (see test_audio_devices._play_tone).
    """
    devices = sd.query_devices()
    index = next(
        (i for i, d in enumerate(devices) if d["name"] == output and d["max_output_channels"] > 0),
        None,
    )
    assert index is not None, f"no output device named {output!r}"
    rate = int(devices[index]["default_samplerate"])
    t = np.arange(round(seconds * rate)) / rate
    sd.play(
        (0.5 * np.sin(2 * np.pi * hz * t)).astype(np.float32), rate, device=index, blocking=True
    )
