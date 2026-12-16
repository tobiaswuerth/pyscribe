"""Imported only inside the engine process by its dotted path, so the UI never loads torch."""

import sys
from collections.abc import Callable
from dataclasses import dataclass

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import (
    AsrEngine,
    ComputeDevice,
    ModelPreset,
    TranscriptionOptions,
    preset,
)
from pyscribe.engine import tensors  # before whisper: CTranslate2 uses the cuDNN that torch loads
from pyscribe.engine.api import EngineRequest, Keep, Report
from pyscribe.engine.diarize import PyannoteDiarizer
from pyscribe.engine.hardware import Processor
from pyscribe.engine.parakeet import ParakeetRecognizer
from pyscribe.engine.pipeline import (
    DiarizerFactory,
    KeptModels,
    Recognizer,
    RecognizerFactory,
    processor_for,
    transcribe_tracks,
)
from pyscribe.engine.whisper import WhisperRecognizer

Transcribe = Callable[[EngineRequest, Report, RecognizerFactory, DiarizerFactory, Keep], Transcript]
_CHOOSE_CPU = "choose Processor (CPU) as the device in the transcription settings."


def load_recognizer(
    preset: ModelPreset,
    device: Processor,
    report: Report,
    *,
    whisper: RecognizerFactory = WhisperRecognizer,
    parakeet: RecognizerFactory = ParakeetRecognizer,
) -> Recognizer:
    if preset.engine is AsrEngine.WHISPER:
        return whisper(preset, device, report)
    return parakeet(preset, device, report)


def _uses_the_device(options: TranscriptionOptions) -> bool:
    return options.diarize or preset(options.model).engine is AsrEngine.WHISPER


@dataclass(frozen=True)
class Gpu:
    available: Callable[[], bool] = tensors.cuda_available
    built_with_cuda: Callable[[], bool] = tensors.built_with_cuda
    platform: str = sys.platform
    mps_available: Callable[[], bool] = tensors.mps_available


def _no_cuda(gpu: Gpu) -> UserError:
    on_a_mac = gpu.platform == "darwin"  # a variable, so that no platform check hides the rest
    if on_a_mac:
        return UserError(f"A Mac has no CUDA GPU; {_CHOOSE_CPU}")
    if not gpu.built_with_cuda():
        return UserError(
            "PyTorch was installed without CUDA support. With an NVIDIA GPU, reinstall PyScribe "
            f"as the README shows (--torch-backend auto); without one, {_CHOOSE_CPU}"
        )
    return UserError(f"No CUDA GPU on this computer; {_CHOOSE_CPU}")


KEPT = KeptModels(load_recognizer, PyannoteDiarizer)
"""The engine process runs one job after another; the models of one stay for the next."""


def run(
    request: EngineRequest,
    report: Report,
    keep: Keep,
    *,
    transcribe: Transcribe = transcribe_tracks,
    gpu: Gpu = Gpu(),
) -> Transcript:
    options = request.options
    if options.device is ComputeDevice.CUDA and _uses_the_device(options) and not gpu.available():
        # Checked before any model loads; on a worker the message reaches the client.
        raise _no_cuda(gpu)
    apple_gpu = processor_for(request) is Processor.APPLE_GPU
    if apple_gpu and _uses_the_device(options) and not gpu.mps_available():
        msg = "This Mac's GPU cannot be used: PyTorch finds no Metal device on it."
        raise UserError(msg)
    return transcribe(request, report, KEPT.recognizer, KEPT.diarizer, keep)
