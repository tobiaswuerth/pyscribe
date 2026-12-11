from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch
from engine_pipeline_helpers import keep_nothing, write_tone
from fake_engine_libs import (
    FakeWhisperModel,
    FakeWhisperPipeline,
    fake_whisper_libs,
    no_fetch,
    no_report,
)

from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, TranscriptionOptions, preset
from pyscribe.engine import whisper
from pyscribe.engine.api import EngineRequest, Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.diarize import PyannoteDiarizer
from pyscribe.engine.hardware import Processor
from pyscribe.engine.pipeline import Diarizer, Recognizer, transcribe_tracks


def _request(
    tracks: tuple[str, ...], *, device: ComputeDevice, apple_gpu: bool, diarize: bool = True
) -> EngineRequest:
    options = TranscriptionOptions(device=device, diarize=diarize)
    return EngineRequest(tracks=tracks, options=options, apple_gpu=apple_gpu)


class _NoWords:
    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        del audio, language, on_progress
        return []


class _NoTurns:
    def diarize(self, audio: Audio, on_progress: Callable[[float], None]) -> list[SpeakerTurn]:
        del audio, on_progress
        return []


@pytest.mark.parametrize(
    ("device", "apple_gpu", "processor"),
    [
        (ComputeDevice.CPU, True, Processor.APPLE_GPU),
        (ComputeDevice.CPU, False, Processor.CPU),
        (ComputeDevice.CUDA, True, Processor.CUDA),
        (ComputeDevice.CUDA, False, Processor.CUDA),
    ],
)
def test_the_apple_gpu_runs_the_models_only_where_the_processor_was_chosen(
    tmp_path: Path, device: ComputeDevice, *, apple_gpu: bool, processor: Processor
) -> None:
    track = tmp_path / "01-mic.flac"
    write_tone(track, 1.0)
    loaded: list[Processor] = []

    def load_recognizer(chosen: ModelPreset, on: Processor, report: Report) -> Recognizer:
        del chosen, report
        loaded.append(on)
        return _NoWords()

    def load_diarizer(on: Processor, report: Report) -> Diarizer:
        del report
        loaded.append(on)
        return _NoTurns()

    request = _request((str(track),), device=device, apple_gpu=apple_gpu)
    transcribe_tracks(request, lambda *_: None, load_recognizer, load_diarizer, keep_nothing)

    assert loaded == [processor, processor]


def test_whisper_on_the_apple_gpu_runs_in_half_precision_without_cublas() -> None:
    created: list[FakeWhisperPipeline] = []
    cublas: list[str] = []
    german = preset("german-turbo")

    recognizer = whisper.WhisperRecognizer(
        german,
        Processor.APPLE_GPU,
        lambda *_: None,
        libs=fake_whisper_libs([], created, load_cublas=lambda: cublas.append("loaded")),
    )

    [pipeline] = created
    recognizer.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "de", lambda _f: None)
    assert pipeline.model == FakeWhisperModel(f"/models/{german.id}", "mps", "float16")
    assert [options["batch_size"] for _, options in pipeline.calls] == [8]
    assert cublas == []


class _Movable:
    def __init__(self) -> None:
        self.moved_to: list[torch.device] = []

    def to(self, device: torch.device) -> "_Movable":
        self.moved_to.append(device)
        return self

    def __call__(self, inputs: dict[str, object], hook: object) -> object:
        del inputs, hook
        return None


def test_speakers_are_separated_on_the_apple_gpu_when_it_was_chosen() -> None:
    pipeline = _Movable()

    PyannoteDiarizer(
        Processor.APPLE_GPU, no_report, fetch=no_fetch, load_pipeline=lambda _repo: pipeline
    )

    assert pipeline.moved_to == [torch.device("mps")]
