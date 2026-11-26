"""pyannote speaker-diarization-community-1, fed in-memory audio.

Passing a waveform instead of a path avoids torchcodec, which fails to load its FFmpeg DLLs on
many Windows machines.
"""

import torch
from huggingface_hub.errors import HfHubHTTPError
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput

from pyscribe.domain.transcript import SpeakerTurn
from pyscribe.domain.transcription import ComputeDevice
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio

DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
_ACCESS_HELP = (
    f"Accept the model's terms at https://huggingface.co/{DIARIZATION_MODEL}, log in with "
    "`hf auth login` (or set HF_TOKEN), or turn off speaker separation in the settings."
)


class DiarizationUnavailableError(RuntimeError):
    pass


class PyannoteDiarizer:
    def __init__(self, device: ComputeDevice) -> None:
        try:
            pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL)
        except (OSError, ValueError, HfHubHTTPError) as error:
            msg = f"Cannot load {DIARIZATION_MODEL}: {error}\n{_ACCESS_HELP}"
            raise DiarizationUnavailableError(msg) from error
        if pipeline is None:
            msg = f"Cannot load {DIARIZATION_MODEL}.\n{_ACCESS_HELP}"
            raise DiarizationUnavailableError(msg)
        self._pipeline = pipeline.to(torch.device(device.value))

    def diarize(
        self, audio: Audio, min_speakers: int | None, max_speakers: int | None
    ) -> list[SpeakerTurn]:
        output = self._pipeline(
            {"waveform": torch.from_numpy(audio)[None], "sample_rate": SAMPLE_RATE},
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        if not isinstance(output, DiarizeOutput):
            msg = f"{DIARIZATION_MODEL} returned {type(output).__name__}, expected DiarizeOutput."
            raise TypeError(msg)
        return [
            SpeakerTurn(start=float(segment.start), end=float(segment.end), speaker=str(label))
            for segment, _, label in output.exclusive_speaker_diarization.itertracks(
                yield_label=True
            )
        ]
