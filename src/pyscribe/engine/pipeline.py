"""Orchestration: mix all tracks into one, recognise words, find speakers, build the transcript.

The tracks of a recording all start at the same instant (the recorder pads silence), so they are
simply overlaid: the models then hear the conversation as one room would, and each voice is
separated once by diarization instead of per device.

Model adapters are passed in, so this module stays free of heavy imports and testable with fakes.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pyscribe.domain.transcript import (
    SpeakerTurn,
    Transcript,
    Word,
    assign_speakers,
    build_utterances,
)
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, preset
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio, decode_mono_16k, mix_down

ASR_SHARE = 0.85
"""Share of the progress bar given to recognition; diarization gets the rest."""


class Recognizer(Protocol):
    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]: ...


class Diarizer(Protocol):
    def diarize(
        self, audio: Audio, min_speakers: int | None, max_speakers: int | None
    ) -> list[SpeakerTurn]: ...


RecognizerFactory = Callable[[ModelPreset, ComputeDevice, Report], Recognizer]
DiarizerFactory = Callable[[ComputeDevice], Diarizer]


def transcribe_tracks(
    request: EngineRequest,
    report: Report,
    load_recognizer: RecognizerFactory,
    load_diarizer: DiarizerFactory,
) -> Transcript:
    options = request.options
    report("Loading speech model", 0.0)
    recognizer = load_recognizer(preset(options.model), options.device, report)
    report("Reading audio", 0.0)
    audio = mix_down(decode_mono_16k(Path(path)) for path in request.tracks)
    words = recognizer.transcribe(
        audio, options.language, lambda fraction: report("Transcribing", ASR_SHARE * fraction)
    )
    turns: list[SpeakerTurn] = []
    if options.diarize and words and len(audio) >= SAMPLE_RATE:
        report("Loading speaker model", ASR_SHARE)
        diarizer = load_diarizer(options.device)
        report("Finding speakers", ASR_SHARE)
        turns = diarizer.diarize(audio, options.min_speakers, options.max_speakers)
    report("Done", 1.0)
    return Transcript(
        utterances=tuple(build_utterances(words, assign_speakers(words, turns))),
        model=options.model,
        language=options.language,
    )
