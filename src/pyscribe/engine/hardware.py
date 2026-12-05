"""Which device a computer can use, found without loading PyTorch."""

import ctypes.util
import shutil
import sys
from collections.abc import Callable

from pyscribe.domain.transcription import ComputeDevice


def has_nvidia_driver() -> bool:
    """Whether an NVIDIA driver is installed: its tool or its management library is found."""
    tool = shutil.which("nvidia-smi")
    return tool is not None or ctypes.util.find_library("nvidia-ml") is not None


def default_device(
    platform: str = sys.platform, nvidia_driver: Callable[[], bool] = has_nvidia_driver
) -> ComputeDevice:
    """The device a first start should choose: the GPU only where an NVIDIA driver is present.

    A Mac has no CUDA at all, and a computer without the driver would fail its first
    transcription on the GPU the settings otherwise start with.
    """
    if platform == "darwin" or not nvidia_driver():
        return ComputeDevice.CPU
    return ComputeDevice.CUDA
