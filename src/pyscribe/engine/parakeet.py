from collections.abc import Callable, Iterable
from functools import partial
from typing import Final, Protocol

import onnx_asr
from onnx_asr.utils import SampleRates

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.hardware import Processor
from pyscribe.engine.hub import HuggingFace, fetch_model, offline_explained, speech_model_name
from pyscribe.engine.tokens import clamped, words_from_tokens

_CPU = ["CPUExecutionProvider"]
_BATCH = 4


class _Segment(Protocol):
    start: float
    end: float
    tokens: list[str] | None
    timestamps: list[float] | None


class _Asr(Protocol):
    def recognize(
        self, audio: Audio, *, sample_rate: SampleRates, batch_size: int
    ) -> Iterable[_Segment]: ...


class _SegmentedModel(Protocol):
    def with_timestamps(self) -> _Asr: ...


class _Model[V](Protocol):
    def with_vad(self, vad: V, /) -> _SegmentedModel: ...


class ModelLoader[V](Protocol):
    def __call__(self, name: str, /, *, quantization: str, providers: list[str]) -> _Model[V]: ...


class VadLoader[V](Protocol):
    def __call__(self, name: str, /, *, providers: list[str]) -> V: ...


def asr_loader[V](model: ModelLoader[V], vad: VadLoader[V]) -> Callable[[str], _Asr]:
    def load(name: str) -> _Asr:
        loaded = model(name, quantization="int8", providers=_CPU)
        return loaded.with_vad(vad("silero", providers=_CPU)).with_timestamps()

    return load


_ONNX_ASR: Final = asr_loader(onnx_asr.load_model, onnx_asr.load_vad)


_FETCH = partial(fetch_model, HuggingFace())


class ParakeetRecognizer:
    """Each Parakeet model knows its languages; the language option is ignored."""

    def __init__(
        self,
        preset: ModelPreset,
        device: Processor,
        report: Report,
        *,
        load: Callable[[str], _Asr] = _ONNX_ASR,
        fetch: Callable[[ModelPreset, Report], None] = _FETCH,
    ) -> None:
        del device  # onnxruntime's CPU build is what PyScribe installs; this engine is the CPU path
        fetch(preset, report)
        report("Loading speech model", 0.0)
        with offline_explained(speech_model_name(preset)):
            self._asr = load(preset.source)

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        del language
        duration = len(audio) / SAMPLE_RATE
        if duration == 0:
            return []
        words: list[Word] = []
        earliest = 0.0
        for segment in self._asr.recognize(audio, sample_rate=SAMPLE_RATE, batch_size=_BATCH):
            # A segment lies in the audio and starts no earlier than the last word before it.
            start = clamped(segment.start, earliest, duration)
            end = clamped(segment.end, start, duration)
            tokens = segment.tokens or []
            found = words_from_tokens(
                tokens, _starts(segment, len(tokens), end - start), start, end
            )
            words.extend(found)
            earliest = found[-1].start if found else start
            on_progress(end / duration)
        return words


def _starts(segment: _Segment, count: int, span: float) -> list[float]:
    # Without a time for each token, the words are spread over the segment.
    timestamps = segment.timestamps or []
    if len(timestamps) == count:
        return timestamps
    return [span * index / count for index in range(count)]
