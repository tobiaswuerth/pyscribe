# faster-whisper ships no types.
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
from ctranslate2.models import Whisper

class Word:
    start: float
    end: float
    word: str
    probability: float

class Segment:
    start: float
    end: float
    text: str
    words: list[Word] | None

class TranscriptionInfo:
    language: str
    duration: float

class WhisperModel:
    model: Whisper
    def __init__(
        self,
        model_size_or_path: str,
        device: str = ...,
        device_index: int | list[int] = ...,
        compute_type: str = ...,
    ) -> None: ...

class BatchedInferencePipeline:
    model: WhisperModel
    def __init__(self, model: WhisperModel) -> None: ...
    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        *,
        language: str | None = ...,
        batch_size: int = ...,
        word_timestamps: bool = ...,
    ) -> tuple[Iterable[Segment], TranscriptionInfo]: ...
