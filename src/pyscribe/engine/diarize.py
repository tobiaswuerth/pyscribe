"""pyannote speaker-diarization-community-1, fed in-memory audio.

Passing a waveform instead of a path avoids torchcodec, which fails to load its FFmpeg DLLs on
many Windows machines.
"""

import torch
from huggingface_hub.errors import HfHubHTTPError
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput

from pyscribe.domain.transcript import SpeakerTurn
from pyscribe.domain.transcription import DIARIZATION_REPO, ComputeDevice
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio

_ACCESS_HELP = (
    f"Accept the model's terms at https://huggingface.co/{DIARIZATION_REPO}, then set your "
    "Hugging Face token in PyScribe's settings (Speaker separation); when a remote worker "
    "transcribes, set it on the worker computer instead (the HF_TOKEN environment variable). "
    "Or turn off speaker separation in the settings."
)


class DiarizationUnavailableError(RuntimeError):
    pass


class PyannoteDiarizer:
    def __init__(self, device: ComputeDevice) -> None:
        try:
            pipeline = Pipeline.from_pretrained(DIARIZATION_REPO)
        except (OSError, ValueError, HfHubHTTPError) as error:
            msg = f"Cannot load {DIARIZATION_REPO}: {error}\n{_ACCESS_HELP}"
            raise DiarizationUnavailableError(msg) from error
        if pipeline is None:
            msg = f"Cannot load {DIARIZATION_REPO}.\n{_ACCESS_HELP}"
            raise DiarizationUnavailableError(msg)
        self._pipeline = pipeline.to(torch.device(device.value))

    def diarize(self, audio: Audio) -> list[SpeakerTurn]:
        """Find who speaks when; the number of voices is estimated by the model itself."""
        output = self._pipeline(
            {"waveform": torch.from_numpy(audio)[None], "sample_rate": SAMPLE_RATE}
        )
        if not isinstance(output, DiarizeOutput):
            msg = f"{DIARIZATION_REPO} returned {type(output).__name__}, expected DiarizeOutput."
            raise TypeError(msg)
        return [
            SpeakerTurn(start=float(segment.start), end=float(segment.end), speaker=str(label))
            for segment, _, label in output.exclusive_speaker_diarization.itertracks(
                yield_label=True
            )
        ]
