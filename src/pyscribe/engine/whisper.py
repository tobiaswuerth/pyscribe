"""faster-whisper (CTranslate2) adapter: batched, VAD-filtered, word timestamps."""

from collections.abc import Callable
from pathlib import Path

import ctranslate2
import torch  # its CUDA/cuDNN DLLs are what CTranslate2 loads on Windows when a GPU model starts
from faster_whisper import BatchedInferencePipeline, WhisperModel
from transformers import WhisperFeatureExtractor, WhisperTokenizer

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.models import ensure_converted

_BATCH = {ComputeDevice.CUDA: 16, ComputeDevice.CPU: 4}
_COMPUTE_TYPE = {ComputeDevice.CUDA: "float16", ComputeDevice.CPU: "int8"}


class WhisperRecognizer:
    def __init__(self, preset: ModelPreset, device: ComputeDevice, report: Report) -> None:
        if device is ComputeDevice.CUDA and not torch.cuda.is_available():
            msg = "No CUDA GPU is available. Choose CPU in the settings or use a remote worker."
            raise RuntimeError(msg)
        if preset.needs_conversion:
            report("Preparing model (first use downloads and converts it)", 0.0)
        path = ensure_converted(preset, convert_whisper)
        self._device = device
        self._pipeline = BatchedInferencePipeline(
            WhisperModel(path, device=device.value, compute_type=_COMPUTE_TYPE[device])
        )

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        duration = len(audio) / SAMPLE_RATE
        if duration == 0:
            return []
        segments, _ = self._pipeline.transcribe(
            audio, language=language, batch_size=_BATCH[self._device], word_timestamps=True
        )
        words: list[Word] = []
        for segment in segments:
            words.extend(
                Word(start=float(w.start), end=float(w.end), text=w.word)
                for w in segment.words or []
            )
            on_progress(min(float(segment.end) / duration, 1.0))
        return words


def convert_whisper(repo: str, out: Path) -> None:
    """Convert a Transformers Whisper checkpoint to CTranslate2 float16.

    Also writes the tokenizer.json and preprocessor_config.json faster-whisper reads; large-v3
    models need the 128 mel bins recorded there.
    """
    ctranslate2.converters.TransformersConverter(repo, load_as_float16=True).convert(
        str(out), quantization="float16", force=True
    )
    WhisperTokenizer.from_pretrained(repo).save_pretrained(str(out))  # writes tokenizer.json
    WhisperFeatureExtractor.from_pretrained(repo).to_json_file(
        str(out / "preprocessor_config.json")
    )
