"""Plays test tones on macOS (sounddevice); imported only there by test_audio_devices."""

import numpy as np
import numpy.typing as npt
import sounddevice as sd


def play(tone: npt.NDArray[np.float32], rate: int, output: str) -> None:
    devices = sd.query_devices()
    index = next(
        (i for i, d in enumerate(devices) if d["name"] == output and d["max_output_channels"] > 0),
        None,
    )
    assert index is not None, f"no output device named {output!r}"
    sd.play(tone, rate, device=index, blocking=True)
