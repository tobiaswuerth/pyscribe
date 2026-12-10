import pytest
import torch

from pyscribe.engine import tensors


@pytest.mark.parametrize("available", [True, False])
def test_the_gpu_is_there_when_pytorch_finds_one(
    monkeypatch: pytest.MonkeyPatch, *, available: bool
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)

    assert tensors.cuda_available() is available


@pytest.mark.parametrize(("version", "built"), [("12.9", True), (None, False)])
def test_a_build_with_cuda_names_its_cuda_version(
    monkeypatch: pytest.MonkeyPatch, version: str | None, *, built: bool
) -> None:
    monkeypatch.setattr(torch.version, "cuda", version)

    assert tensors.built_with_cuda() is built


@pytest.mark.parametrize("available", [True, False])
def test_the_apple_gpu_is_there_when_pytorch_finds_metal(
    monkeypatch: pytest.MonkeyPatch, *, available: bool
) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)

    assert tensors.mps_available() is available
