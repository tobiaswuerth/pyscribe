"""The real engine: the model adapters wired into the pipeline.

Imported only inside the engine process by its dotted path, so the UI never loads torch.
"""

import torch  # before whisper: CTranslate2 loads torch's CUDA/cuDNN DLLs on Windows

from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import AsrEngine, ComputeDevice, ModelPreset
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.diarize import PyannoteDiarizer
from pyscribe.engine.parakeet import ParakeetRecognizer
from pyscribe.engine.pipeline import Recognizer, transcribe_tracks
from pyscribe.engine.whisper import WhisperRecognizer


def load_recognizer(preset: ModelPreset, device: ComputeDevice, report: Report) -> Recognizer:
    if preset.engine is AsrEngine.WHISPER:
        return WhisperRecognizer(preset, device, report)
    return ParakeetRecognizer(preset, device, report)


def run(request: EngineRequest, report: Report) -> Transcript:
    if request.options.device is ComputeDevice.CUDA and not torch.cuda.is_available():
        # Checked before any model loads; on a worker the message reaches the client.
        msg = (
            "No CUDA GPU on this computer. Choose Processor (CPU) as the device in the "
            "transcription settings."
        )
        raise RuntimeError(msg)
    return transcribe_tracks(request, report, load_recognizer, PyannoteDiarizer)
