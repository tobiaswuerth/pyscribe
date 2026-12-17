import numpy as np
import pytest
import torch
from fake_engine_libs import (
    FakeSegment,
    FakeWhisperPipeline,
    fake_whisper_libs,
    no_fetch,
    no_report,
)
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pyannote.core import Annotation

from pyscribe.domain.transcription import preset
from pyscribe.engine import diarize
from pyscribe.engine.audio_io import SAMPLE_RATE
from pyscribe.engine.hardware import Processor
from pyscribe.engine.whisper import WhisperRecognizer

SECOND = np.full(SAMPLE_RATE, 0.25, dtype=np.float32)


@pytest.fixture(autouse=True)
def released(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the GPU caches torch gives back; off a Mac, Metal's own refuses to run."""
    given_back: list[str] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: given_back.append("cuda"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: given_back.append("mps"))
    return given_back


def _ignore(fraction: float) -> None:
    del fraction


def _whisper(device: Processor) -> tuple[WhisperRecognizer, FakeWhisperPipeline]:
    created: list[FakeWhisperPipeline] = []
    recognizer = WhisperRecognizer(
        preset("german-turbo"), device, no_report, libs=fake_whisper_libs([], created)
    )
    [pipeline] = created
    pipeline.segments = [FakeSegment(0.0, 1.0)]
    return recognizer, pipeline


def test_whisper_is_on_the_gpu_only_while_it_transcribes() -> None:
    recognizer, pipeline = _whisper(Processor.CUDA)

    for _ in range(2):
        recognizer.transcribe(SECOND, "de", _ignore)
        assert not pipeline.model.model.on_device

    assert pipeline.on_device_while_running == [True, True]


def test_whisper_leaves_the_gpu_after_a_recording_without_sound() -> None:
    recognizer, pipeline = _whisper(Processor.CUDA)

    assert recognizer.transcribe(np.zeros(0, dtype=np.float32), "de", _ignore) == []

    assert not pipeline.model.model.on_device


def test_whisper_leaves_the_gpu_when_its_transcription_fails() -> None:
    recognizer, pipeline = _whisper(Processor.CUDA)
    pipeline.failure = RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        recognizer.transcribe(SECOND, "de", _ignore)

    assert not pipeline.model.model.on_device


@pytest.mark.parametrize("device", [Processor.CPU, Processor.APPLE_GPU])
def test_whisper_elsewhere_stays_where_it_was_loaded(device: Processor) -> None:
    recognizer, pipeline = _whisper(device)

    recognizer.transcribe(SECOND, "de", _ignore)

    assert pipeline.model.model.on_device
    assert pipeline.on_device_while_running == [True]


class _Speakers:
    def __init__(
        self, failure: Exception | None = None, move_failure: Exception | None = None
    ) -> None:
        self.at = torch.device("cpu")
        self.ran_at: list[str] = []
        self._failure = failure
        self._move_failure = move_failure

    def to(self, device: torch.device) -> "_Speakers":
        self.at = device
        if self._move_failure is not None and device.type != "cpu":
            raise self._move_failure
        return self

    def __call__(self, inputs: dict[str, object], hook: diarize.Hook) -> DiarizeOutput:
        del inputs, hook
        self.ran_at.append(self.at.type)
        if self._failure is not None:
            raise self._failure
        return DiarizeOutput(
            speaker_diarization=Annotation(), exclusive_speaker_diarization=Annotation()
        )


def _diarizer(device: Processor, speakers: _Speakers) -> diarize.PyannoteDiarizer:
    return diarize.PyannoteDiarizer(
        device, no_report, fetch=no_fetch, load_pipeline=lambda _repo: speakers
    )


@pytest.mark.parametrize(
    ("device", "runs_at"),
    [(Processor.CUDA, "cuda"), (Processor.APPLE_GPU, "mps"), (Processor.CPU, "cpu")],
)
def test_the_speaker_model_waits_on_the_processor_until_speakers_are_separated(
    device: Processor, runs_at: str
) -> None:
    speakers = _Speakers()
    diarizer = _diarizer(device, speakers)
    assert speakers.at.type == "cpu"

    diarizer.diarize(SECOND, _ignore)

    assert speakers.ran_at == [runs_at]
    assert speakers.at.type == "cpu"


def test_the_speaker_model_leaves_the_gpu_when_separating_speakers_fails() -> None:
    speakers = _Speakers(RuntimeError("CUDA out of memory"))
    diarizer = _diarizer(Processor.CUDA, speakers)

    with pytest.raises(RuntimeError, match="out of memory"):
        diarizer.diarize(SECOND, _ignore)

    assert speakers.ran_at == ["cuda"]
    assert speakers.at.type == "cpu"


def test_the_speaker_model_leaves_the_gpu_when_moving_it_there_fails() -> None:
    speakers = _Speakers(move_failure=RuntimeError("CUDA out of memory"))
    diarizer = _diarizer(Processor.CUDA, speakers)

    with pytest.raises(RuntimeError, match="out of memory"):
        diarizer.diarize(SECOND, _ignore)

    assert speakers.ran_at == []
    assert speakers.at.type == "cpu"


@pytest.mark.parametrize(
    ("device", "given_back"),
    [(Processor.CUDA, ["cuda"]), (Processor.APPLE_GPU, ["mps"]), (Processor.CPU, [])],
)
def test_the_memory_the_speaker_model_held_on_a_gpu_is_given_back(
    released: list[str], device: Processor, given_back: list[str]
) -> None:
    _diarizer(device, _Speakers()).diarize(SECOND, _ignore)

    assert released == given_back
