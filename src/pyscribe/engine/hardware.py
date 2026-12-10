"""Found without loading PyTorch."""

import ctypes.util
import platform as platforms
import shutil
import sys
from collections.abc import Callable
from enum import StrEnum

from pyscribe.domain.transcription import ComputeDevice


class Processor(StrEnum):
    """What a model runs on. The Apple GPU is a switch of this computer, not a device choice."""

    CPU = "cpu"
    CUDA = "cuda"
    APPLE_GPU = "mps"


def on_apple_silicon(platform: str = sys.platform, machine: str = platforms.machine()) -> bool:
    return platform == "darwin" and machine == "arm64"


def has_nvidia_driver() -> bool:
    tool = shutil.which("nvidia-smi")
    return tool is not None or ctypes.util.find_library("nvidia-ml") is not None


def default_device(
    platform: str = sys.platform, nvidia_driver: Callable[[], bool] = has_nvidia_driver
) -> ComputeDevice:
    # A Mac has no CUDA at all, and a computer without the driver would fail its first transcription
    # on the GPU the settings otherwise start with.
    if platform == "darwin" or not nvidia_driver():
        return ComputeDevice.CPU
    return ComputeDevice.CUDA
