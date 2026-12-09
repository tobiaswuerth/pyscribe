from collections.abc import Callable, Iterable
from typing import Final, Protocol, cast

import onnx_asr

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
    def recognize(self, audio: Audio, *, sample_rate: int) -> Iterable[_Segment]: ...


class _SegmentedModel(Protocol):
    def with_timestamps(self) -> _Asr: ...


class _Model(Protocol):
    def with_vad(self, vad: object, *, batch_size: int) -> _SegmentedModel: ...


class OnnxAsr(Protocol):
    def load_model(self, name: str, *, quantization: str, providers: list[str]) -> _Model: ...

    def load_vad(self, name: str, *, providers: list[str]) -> object: ...


_ONNX_ASR: Final = cast("OnnxAsr", onnx_asr)


class ParakeetRecognizer:
    """Each Parakeet model knows its languages; the language option is ignored."""

    def __init__(
        self,
        preset: ModelPreset,
        device: ComputeDevice,
        report: Report,
        *,
        onnx: OnnxAsr = _ONNX_ASR,
    ) -> None:
        del device  # onnxruntime's CPU build is what PyScribe installs; this engine is the CPU path
        report("Loading speech model", 0.0)
        model = onnx.load_model(preset.source, quantization="int8", providers=_CPU)
        vad = onnx.load_vad("silero", providers=_CPU)
        self._asr = model.with_vad(vad, batch_size=4).with_timestamps()

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        del language
        duration = len(audio) / SAMPLE_RATE
        if duration == 0:
            return []
        words: list[Word] = []
        for segment in self._asr.recognize(audio, sample_rate=SAMPLE_RATE):
            words.extend(
                words_from_tokens(
                    segment.tokens or [], segment.timestamps or [], segment.start, segment.end
                )
            )
            on_progress(min(segment.end / duration, 1.0))
        return words
