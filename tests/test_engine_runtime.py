import sys
from collections.abc import Callable

import pytest
import torch

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript, Word
from pyscribe.domain.transcription import (
    ComputeDevice,
    TranscriptionOptions,
    preset,
)
from pyscribe.engine import runtime
from pyscribe.engine.api import EngineRequest
from pyscribe.engine.audio_io import Audio
from pyscribe.engine.diarize import PyannoteDiarizer


def _never_transcribe(*args: object) -> Transcript:
    del args
    msg = "a model was loaded"
    raise AssertionError(msg)


def _ignore_progress(stage: str, fraction: float) -> None:
    del stage, fraction


def _no_gpu(monkeypatch: pytest.MonkeyPatch, *, platform: str, cuda_build: str | None) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", cuda_build)
    monkeypatch.setattr(sys, "platform", platform)


def _request(model: str = "german-turbo", *, diarize: bool = True) -> EngineRequest:
    options = TranscriptionOptions(model=model, device=ComputeDevice.CUDA, diarize=diarize)
    return EngineRequest(tracks=("never-read.flac",), options=options)


@pytest.mark.parametrize(
    ("platform", "cuda_build", "expected"),
    [
        ("linux", "12.9", r"No CUDA GPU on this computer; choose Processor \(CPU\)"),
        ("win32", None, r"installed without CUDA support.*--torch-backend auto.*Processor \(CPU\)"),
        ("darwin", None, r"A Mac has no CUDA GPU; choose Processor \(CPU\)"),
    ],
    ids=["no gpu", "cpu build of pytorch", "mac"],
)
def test_choosing_the_gpu_without_one_fails_before_loading_models_and_names_the_cause(
    monkeypatch: pytest.MonkeyPatch, platform: str, cuda_build: str | None, expected: str
) -> None:
    _no_gpu(monkeypatch, platform=platform, cuda_build=cuda_build)

    with pytest.raises(UserError, match=expected):
        runtime.run(_request(), _ignore_progress, transcribe=_never_transcribe)


@pytest.mark.parametrize(
    ("model", "diarize", "refused"),
    [
        ("german-turbo", False, True),
        ("parakeet-cpu", True, True),
        ("parakeet-cpu", False, False),  # nothing does: Parakeet always runs on the CPU
    ],
)
def test_the_gpu_is_demanded_only_when_a_part_of_the_job_uses_it(
    monkeypatch: pytest.MonkeyPatch, model: str, *, diarize: bool, refused: bool
) -> None:
    _no_gpu(monkeypatch, platform="linux", cuda_build="12.9")
    transcript = Transcript(utterances=(), model=model, language="de")

    def transcribe(*_args: object) -> Transcript:
        return transcript

    request = _request(model, diarize=diarize)
    if refused:
        with pytest.raises(UserError):
            runtime.run(request, _ignore_progress, transcribe=transcribe)
    else:
        assert runtime.run(request, _ignore_progress, transcribe=transcribe) is transcript


class _Marker:
    def __init__(self, *args: object) -> None:
        self.args = args

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        raise NotImplementedError


class Whisper(_Marker):
    pass


class Parakeet(_Marker):
    pass


@pytest.mark.parametrize(
    ("model", "adapter"), [("german-turbo", "Whisper"), ("parakeet-cpu", "Parakeet")]
)
def test_each_model_is_loaded_by_its_own_adapter(model: str, adapter: str) -> None:
    recognizer = runtime.load_recognizer(
        preset(model),
        ComputeDevice.CPU,
        _ignore_progress,
        whisper=Whisper,
        parakeet=Parakeet,
    )

    assert type(recognizer).__name__ == adapter
    assert isinstance(recognizer, _Marker)
    assert recognizer.args == (preset(model), ComputeDevice.CPU, _ignore_progress)


@pytest.mark.parametrize(
    ("device", "cuda_available"),
    [(ComputeDevice.CPU, False), (ComputeDevice.CUDA, True)],
)
def test_run_transcribes_with_the_real_adapters_when_the_device_is_usable(
    monkeypatch: pytest.MonkeyPatch, device: ComputeDevice, *, cuda_available: bool
) -> None:
    transcript = Transcript(utterances=(), model="german-turbo", language="de")
    calls: list[tuple[object, ...]] = []

    def fake_transcribe(*args: object) -> Transcript:
        calls.append(args)
        return transcript

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    request = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions(device=device))

    result = runtime.run(request, _ignore_progress, transcribe=fake_transcribe)

    assert result is transcript
    assert calls == [(request, _ignore_progress, runtime.load_recognizer, PyannoteDiarizer)]
