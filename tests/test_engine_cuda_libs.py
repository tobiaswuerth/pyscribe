"""CTranslate2 is built for CUDA 12: the engine loads cuBLAS 12 itself, whatever CUDA torch has."""

import sys
from ctypes import CDLL, RTLD_GLOBAL
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from pyscribe.engine import cuda_libs


class FakeDistribution:
    def __init__(self, root: Path) -> None:
        self.root = root

    def locate_file(self, path: str) -> Path:
        return self.root / path


def _recorded_loads(monkeypatch: pytest.MonkeyPatch, site: Path) -> list[tuple[str, int]]:
    loaded: list[tuple[str, int]] = []
    monkeypatch.setattr(cuda_libs, "distribution", lambda name: FakeDistribution(site / name))
    monkeypatch.setattr(cuda_libs, "CDLL", lambda path, mode: loaded.append((path, mode)))
    return loaded


@pytest.mark.parametrize(
    ("platform", "files"),
    [
        ("win32", ["bin/cublasLt64_12.dll", "bin/cublas64_12.dll"]),
        ("linux", ["lib/libcublasLt.so.12", "lib/libcublas.so.12"]),
    ],
)
def test_cublas_12_loads_from_nvidias_package_cublaslt_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, platform: str, files: list[str]
) -> None:
    loaded = _recorded_loads(monkeypatch, tmp_path)

    cuda_libs.load_cublas(platform)

    package = tmp_path / "nvidia-cublas-cu12" / "nvidia" / "cublas"
    assert loaded == [(str(package / f), RTLD_GLOBAL) for f in files]


def _missing(name: str) -> FakeDistribution:
    raise PackageNotFoundError(name)


def test_macos_has_no_cuda_and_neither_needs_nor_loads_cublas(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    loaded = _recorded_loads(monkeypatch, tmp_path)
    monkeypatch.setattr(cuda_libs, "distribution", _missing)

    cuda_libs.load_cublas("darwin")

    assert loaded == []


def test_a_missing_cublas_package_says_how_to_fix_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda_libs, "distribution", _missing)

    with pytest.raises(RuntimeError, match=r"Reinstall PyScribe.*Processor \(CPU\)"):
        cuda_libs.load_cublas("win32")


def test_the_cublas_of_this_computer_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names match the installed nvidia-cublas-cu12; loading it needs no GPU or driver."""
    loaded: list[str] = []

    def recorded(path: str, mode: int) -> CDLL:
        loaded.append(path)
        return CDLL(path, mode=mode)

    monkeypatch.setattr(cuda_libs, "CDLL", recorded)

    cuda_libs.load_cublas()

    assert len(loaded) == len(cuda_libs.CUBLAS_LIBRARIES.get(sys.platform, ()))
