# The tracks of a recording all start at the same instant (the recorder pads silence), so they are
# simply overlaid: the models then hear the conversation as one room would, and each voice is
# separated once by diarization instead of per device.
#
# Model adapters are passed in, so this module stays free of heavy imports and testable with fakes.

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from pyscribe.domain.cuts import within
from pyscribe.domain.transcript import (
    SpeakerTurn,
    Transcript,
    Word,
    assign_speakers,
    build_utterances,
)
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, preset
from pyscribe.engine.api import EngineRequest, Keep, Report
from pyscribe.engine.audio_io import (
    SAMPLE_RATE,
    Audio,
    AudioDecodeError,
    read_mixed,
)
from pyscribe.engine.hardware import Processor

ASR_SHARE = 0.85
"""Diarization gets the rest of the progress bar."""
logger = logging.getLogger(__name__)


class Recognizer(Protocol):
    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]: ...


class Diarizer(Protocol):
    def diarize(self, audio: Audio, on_progress: Callable[[float], None]) -> list[SpeakerTurn]: ...


RecognizerFactory = Callable[[ModelPreset, Processor, Report], Recognizer]
DiarizerFactory = Callable[[Processor, Report], Diarizer]


class _Kept[K, M]:
    def __init__(self) -> None:
        self._kept: tuple[K, M] | None = None

    def get(self, key: K, load: Callable[[], M]) -> M:
        if self._kept is None or self._kept[0] != key:
            self._kept = None  # out of memory before the next model comes in
            self._kept = (key, load())
        return self._kept[1]


class KeptModels:
    def __init__(self, load_recognizer: RecognizerFactory, load_diarizer: DiarizerFactory) -> None:
        self._load_recognizer = load_recognizer
        self._load_diarizer = load_diarizer
        self._recognizer = _Kept[tuple[str, Processor], Recognizer]()
        self._diarizer = _Kept[Processor, Diarizer]()

    def recognizer(self, model: ModelPreset, device: Processor, report: Report) -> Recognizer:
        return self._recognizer.get(
            (model.id, device), lambda: self._load_recognizer(model, device, report)
        )

    def diarizer(self, device: Processor, report: Report) -> Diarizer:
        return self._diarizer.get(device, lambda: self._load_diarizer(device, report))


def processor_for(request: EngineRequest) -> Processor:
    if request.options.device is ComputeDevice.CUDA:
        return Processor.CUDA
    return Processor.APPLE_GPU if request.apple_gpu else Processor.CPU


def _read_tracks(request: EngineRequest, report: Report) -> Audio:
    def skipped(path: Path, error: AudioDecodeError) -> None:
        logger.warning("Skipping the unreadable track %s: %s", path.name, error)
        report(f"Skipping the unreadable track {path.name}", 0.0)

    audio = read_mixed([Path(path) for path in request.tracks], skipped)
    for cut in within(request.cuts, len(audio) / SAMPLE_RATE):
        # Silence: the times of what is kept stay those of the recording.
        audio[round(cut.start_s * SAMPLE_RATE) : round(cut.end_s * SAMPLE_RATE)] = 0.0
    return audio


def _recognized(
    request: EngineRequest, report: Report, load_recognizer: RecognizerFactory, keep: Keep
) -> tuple[Audio, list[Word]]:
    if request.recognized is not None:
        report("Reading audio", 0.0)
        audio = _read_tracks(request, report)
        report("Using the speech recognized before", ASR_SHARE, 1.0)
        return audio, list(request.recognized)
    report("Loading speech model", 0.0)
    recognizer = load_recognizer(preset(request.options.model), processor_for(request), report)
    report("Reading audio", 0.0)
    audio = _read_tracks(request, report)
    words = recognizer.transcribe(
        audio,
        request.options.language,
        lambda fraction: report("Transcribing", ASR_SHARE * fraction, fraction),
    )
    keep(words)
    return audio, words


def transcribe_tracks(
    request: EngineRequest,
    report: Report,
    load_recognizer: RecognizerFactory,
    load_diarizer: DiarizerFactory,
    keep: Keep,
) -> Transcript:
    options = request.options
    diarizer: Diarizer | None = None
    if options.diarize:
        # Loaded first: a missing model licence or login then fails in seconds, not after hours.
        report("Loading speaker model", 0.0)
        diarizer = load_diarizer(processor_for(request), report)
    audio, words = _recognized(request, report, load_recognizer, keep)
    turns: list[SpeakerTurn] = []
    if diarizer is not None and words and len(audio) >= SAMPLE_RATE:

        def finding(fraction: float) -> None:
            report("Finding speakers", ASR_SHARE + (1 - ASR_SHARE) * fraction, fraction)

        finding(0.0)
        turns = diarizer.diarize(audio, finding)
    report("Done", 1.0)
    return Transcript(
        utterances=tuple(build_utterances(words, assign_speakers(words, turns))),
        model=options.model,
        language=options.language,
    )
