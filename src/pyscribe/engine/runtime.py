"""The real engine: the model adapters wired into the pipeline.

Imported only inside the engine process by its dotted path, so the UI never loads torch.
"""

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
    return transcribe_tracks(request, report, load_recognizer, PyannoteDiarizer)
