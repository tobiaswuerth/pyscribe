import sys

import pytest
import torch

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import (
    ComputeDevice,
    TranscriptionOptions,
    preset,
)
from pyscribe.engine import runtime
from pyscribe.engine.api import EngineRequest
from pyscribe.engine.diarize import PyannoteDiarizer


def _never_load(*args: object) -> None:
    del args
    msg = "a model was loaded"
    raise AssertionError(msg)


def _ignore_progress(stage: str, fraction: float) -> None:
    del stage, fraction


def _no_gpu(monkeypatch: pytest.MonkeyPatch, *, platform: str, cuda_build: str | None) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", cuda_build)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(runtime, "PyannoteDiarizer", _never_load)
    monkeypatch.setattr(runtime, "load_recognizer", _never_load)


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
        runtime.run(_request(), _ignore_progress)


@pytest.mark.parametrize(
    ("model", "diarize", "refused"),
    [
        ("german-turbo", False, True),  # Whisper uses the device
        ("parakeet-cpu", True, True),  # the speaker model does
        ("parakeet-cpu", False, False),  # nothing does: Parakeet always runs on the CPU
    ],
)
def test_the_gpu_is_demanded_only_when_a_part_of_the_job_uses_it(
    monkeypatch: pytest.MonkeyPatch, model: str, *, diarize: bool, refused: bool
) -> None:
    _no_gpu(monkeypatch, platform="linux", cuda_build="12.9")
    transcript = Transcript(utterances=(), model=model, language="de")
    monkeypatch.setattr(runtime, "transcribe_tracks", lambda *_args: transcript)

    if refused:
        with pytest.raises(UserError):
            runtime.run(_request(model, diarize=diarize), _ignore_progress)
    else:
        assert runtime.run(_request(model, diarize=diarize), _ignore_progress) is transcript


class _Marker:
    def __init__(self, *args: object) -> None:
        self.args = args


@pytest.mark.parametrize(
    ("model", "adapter"), [("german-turbo", "Whisper"), ("parakeet-cpu", "Parakeet")]
)
def test_each_model_is_loaded_by_its_own_adapter(
    monkeypatch: pytest.MonkeyPatch, model: str, adapter: str
) -> None:
    monkeypatch.setattr(runtime, "WhisperRecognizer", type("Whisper", (_Marker,), {}))
    monkeypatch.setattr(runtime, "ParakeetRecognizer", type("Parakeet", (_Marker,), {}))

    recognizer = runtime.load_recognizer(preset(model), ComputeDevice.CPU, _ignore_progress)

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
    monkeypatch.setattr(runtime, "transcribe_tracks", fake_transcribe)
    request = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions(device=device))

    result = runtime.run(request, _ignore_progress)

    assert result is transcript
    assert calls == [(request, _ignore_progress, runtime.load_recognizer, PyannoteDiarizer)]
