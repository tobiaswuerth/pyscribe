import pytest
import torch

from pyscribe.domain.transcription import ComputeDevice, TranscriptionOptions
from pyscribe.engine import runtime
from pyscribe.engine.api import EngineRequest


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
