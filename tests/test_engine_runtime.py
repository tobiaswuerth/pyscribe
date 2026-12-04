import pytest
import torch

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


def test_choosing_the_gpu_without_one_fails_before_loading_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(runtime, "PyannoteDiarizer", _never_load)
    monkeypatch.setattr(runtime, "load_recognizer", _never_load)
    request = EngineRequest(
        tracks=("never-read.flac",), options=TranscriptionOptions(device=ComputeDevice.CUDA)
    )

    with pytest.raises(RuntimeError, match=r"No CUDA GPU.*Processor \(CPU\)"):
        runtime.run(request, _ignore_progress)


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
