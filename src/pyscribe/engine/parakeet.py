from collections.abc import Callable, Iterable
from typing import Final, Protocol

import onnx_asr
from onnx_asr.utils import SampleRates

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.tokens import words_from_tokens

_CPU = ["CPUExecutionProvider"]


class _Segment(Protocol):
    start: float
    end: float
    tokens: list[str] | None
    timestamps: list[float] | None


class _Asr(Protocol):
    def recognize(self, audio: Audio, *, sample_rate: SampleRates) -> Iterable[_Segment]: ...


class _SegmentedModel(Protocol):
    def with_timestamps(self) -> _Asr: ...


class _Model[V](Protocol):
    def with_vad(self, vad: V, /, *, batch_size: int) -> _SegmentedModel: ...


class ModelLoader[V](Protocol):
    def __call__(self, name: str, /, *, quantization: str, providers: list[str]) -> _Model[V]: ...


class VadLoader[V](Protocol):
    def __call__(self, name: str, /, *, providers: list[str]) -> V: ...


def asr_loader[V](model: ModelLoader[V], vad: VadLoader[V]) -> Callable[[str], _Asr]:
    def load(name: str) -> _Asr:
        loaded = model(name, quantization="int8", providers=_CPU)
        return loaded.with_vad(vad("silero", providers=_CPU), batch_size=4).with_timestamps()

    return load


_ONNX_ASR: Final = asr_loader(onnx_asr.load_model, onnx_asr.load_vad)


class ParakeetRecognizer:
    """Each Parakeet model knows its languages; the language option is ignored."""

    def __init__(
        self,
        preset: ModelPreset,
        device: ComputeDevice,
        report: Report,
        *,
        load: Callable[[str], _Asr] = _ONNX_ASR,
    ) -> None:
        del device  # onnxruntime's CPU build is what PyScribe installs; this engine is the CPU path
        report("Loading speech model", 0.0)
        self._asr = load(preset.source)

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        del language
        duration = len(audio) / SAMPLE_RATE
        if duration == 0:
            return []
        words: list[Word] = []
        for segment in self._asr.recognize(audio, sample_rate=SAMPLE_RATE):
            tokens = segment.tokens or []
            words.extend(
                words_from_tokens(tokens, _starts(segment, len(tokens)), segment.start, segment.end)
            )
            on_progress(min(segment.end / duration, 1.0))
        return words


def _starts(segment: _Segment, count: int) -> list[float]:
    # Without a time for each token, the words are spread over the segment.
    timestamps = segment.timestamps or []
    if len(timestamps) == count:
        return timestamps
    span = segment.end - segment.start
    return [span * index / count for index in range(count)]
