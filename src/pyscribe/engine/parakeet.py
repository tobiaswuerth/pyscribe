"""Parakeet TDT (v2 English, v3 European languages) through onnx-asr: int8 on CPU, Silero VAD."""

from collections.abc import Callable

import onnx_asr

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.tokens import words_from_tokens

_CPU = ["CPUExecutionProvider"]


class ParakeetRecognizer:
    """Each Parakeet model knows its languages; the language option is ignored."""

    def __init__(self, preset: ModelPreset, device: ComputeDevice, report: Report) -> None:
        del device  # onnxruntime's CPU build is what PyScribe installs; this engine is the CPU path
        report("Loading speech model", 0.0)
        model = onnx_asr.load_model(preset.source, quantization="int8", providers=_CPU)
        vad = onnx_asr.load_vad("silero", providers=_CPU)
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
