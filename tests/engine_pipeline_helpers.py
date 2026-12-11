from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.engine.audio_io import Audio


def write_tone(path: Path, seconds: float, rate: int = 48_000, channels: int = 2) -> None:
    t = np.arange(round(seconds * rate)) / rate
    tone = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(path, np.repeat(tone[:, None], channels, axis=1), rate, format="FLAC")


class FakeRecognizer:
    def __init__(self, words: list[Word]) -> None:
        self.words = words
        self.heard: list[Audio] = []

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        assert language == "de"
        self.heard.append(audio)
        on_progress(0.5)
        on_progress(1.0)
        return self.words if float(np.abs(audio).max(initial=0.0)) > 0 else []


class FakeDiarizer:
    def __init__(self) -> None:
        self.heard: list[Audio] = []

    def diarize(self, audio: Audio, on_progress: Callable[[float], None]) -> list[SpeakerTurn]:
        self.heard.append(audio)
        on_progress(0.5)
        return [
            SpeakerTurn(start=0, end=1, speaker="SPEAKER_04"),
            SpeakerTurn(start=1, end=3, speaker="SPEAKER_01"),
        ]


def cut_flac(path: Path, keep: int) -> None:
    """Cut a track short, as when its header was only partly written at a crash."""
    write_tone(path, 1.0)
    path.write_bytes(path.read_bytes()[:keep])


def keep_nothing(words: Sequence[Word]) -> None:
    del words
