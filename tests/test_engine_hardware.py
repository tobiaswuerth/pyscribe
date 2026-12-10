import ctypes.util
import shutil

import pytest

from pyscribe.domain.transcription import ComputeDevice
from pyscribe.engine.hardware import default_device, has_nvidia_driver, on_apple_silicon


@pytest.mark.parametrize(
    ("platform", "driver", "expected"),
    [
        ("darwin", True, ComputeDevice.CPU),  # a Mac has no CUDA, whatever else is installed
        ("darwin", False, ComputeDevice.CPU),
        ("win32", True, ComputeDevice.CUDA),
        ("win32", False, ComputeDevice.CPU),
        ("linux", True, ComputeDevice.CUDA),
        ("linux", False, ComputeDevice.CPU),
    ],
)
def test_the_gpu_is_the_default_only_where_a_driver_can_run_it(
    platform: str, *, driver: bool, expected: ComputeDevice
) -> None:
    assert default_device(platform, lambda: driver) is expected


@pytest.mark.parametrize(
    ("tool", "library", "expected"),
    [
        ("/usr/bin/nvidia-smi", None, True),
        (None, "libnvidia-ml.so.1", True),
        (None, None, False),
    ],
)
def test_a_driver_is_found_by_its_tool_or_its_library(
    monkeypatch: pytest.MonkeyPatch, tool: str | None, library: str | None, *, expected: bool
) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: tool if name == "nvidia-smi" else None)
    monkeypatch.setattr(ctypes.util, "find_library", lambda _name: library)

    assert has_nvidia_driver() is expected


@pytest.mark.parametrize(
    ("platform", "machine", "expected"),
    [("darwin", "arm64", True), ("darwin", "x86_64", False), ("linux", "arm64", False)],
)
def test_only_a_mac_with_apple_silicon_has_an_apple_gpu(
    platform: str, machine: str, *, expected: bool
) -> None:
    assert on_apple_silicon(platform, machine) is expected
