"""CTranslate2 is built for CUDA 12: the engine loads cuBLAS 12 itself, whatever CUDA torch has."""

import sys
from collections.abc import Callable
from ctypes import CDLL, RTLD_GLOBAL
from importlib.metadata import Distribution, PackageNotFoundError
from os import PathLike
from pathlib import Path
from typing import override

import pytest

from pyscribe.domain.errors import describe
from pyscribe.engine import cuda_libs


class FakeDistribution(Distribution):
    def __init__(self, root: Path) -> None:
        self.root = root

    @override
    def read_text(self, filename: str) -> str | None:
        del filename
        return None

    @override
    def locate_file(self, path: str | PathLike[str]) -> Path:
        return self.root / path


def _fake_finder(site: Path) -> Callable[[str], Distribution]:
    def find(name: str) -> Distribution:
        return FakeDistribution(site / name)

    return find


@pytest.mark.parametrize(
    ("platform", "files"),
    [
        ("win32", ["bin/cublasLt64_12.dll", "bin/cublas64_12.dll"]),
        ("linux", ["lib/libcublasLt.so.12", "lib/libcublas.so.12"]),
    ],
)
def test_cublas_12_loads_from_nvidias_package_cublaslt_first(
    tmp_path: Path, platform: str, files: list[str]
) -> None:
    loaded: list[tuple[str, int]] = []

    cuda_libs.load_cublas(
        platform,
        find=_fake_finder(tmp_path),
        load=lambda path, mode: loaded.append((path, mode)),
    )

    package = tmp_path / "nvidia-cublas-cu12" / "nvidia" / "cublas"
    assert loaded == [(str(package / f), RTLD_GLOBAL) for f in files]


def _missing(name: str) -> Distribution:
    raise PackageNotFoundError(name)


def test_macos_has_no_cuda_and_neither_needs_nor_loads_cublas() -> None:
    loaded: list[tuple[str, int]] = []

    cuda_libs.load_cublas(
        "darwin", find=_missing, load=lambda path, mode: loaded.append((path, mode))
    )

    assert loaded == []


def test_a_missing_cublas_package_says_how_to_fix_it() -> None:
    with pytest.raises(RuntimeError, match=r"Reinstall PyScribe.*Processor \(CPU\)") as raised:
        cuda_libs.load_cublas("win32", find=_missing)

    assert describe(raised.value) == cuda_libs.MISSING


def test_a_cublas_that_cannot_be_loaded_says_which_and_how_to_fix_it(tmp_path: Path) -> None:
    def broken(path: str, mode: int) -> CDLL:
        del path, mode
        msg = "[WinError 126] The specified module could not be found"
        raise OSError(msg)

    with pytest.raises(RuntimeError) as raised:
        cuda_libs.load_cublas("win32", find=_fake_finder(tmp_path), load=broken)

    said = describe(raised.value)
    assert said.startswith("NVIDIA's cuBLAS 12 is installed but cannot be loaded")
    assert str(tmp_path / "nvidia-cublas-cu12" / "nvidia/cublas/bin/cublasLt64_12.dll") in said
    assert "WinError 126" in said
    assert said.endswith("or choose Processor (CPU) as the device in the transcription settings.")


def test_the_cublas_of_this_computer_loads() -> None:
    loaded: list[str] = []

    def recorded(path: str, mode: int) -> CDLL:
        loaded.append(path)
        return CDLL(path, mode=mode)

    cuda_libs.load_cublas(load=recorded)

    assert len(loaded) == len(cuda_libs.CUBLAS_LIBRARIES.get(sys.platform, ()))
