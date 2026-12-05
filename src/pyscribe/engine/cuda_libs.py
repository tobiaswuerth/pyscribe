"""The CUDA 12 cuBLAS that CTranslate2 (faster-whisper) needs, whatever CUDA build torch is.

CTranslate2's wheels are built for CUDA 12 only. `--torch-backend auto` installs torch for the
newest CUDA the driver runs, CUDA 13 on current drivers, which brings no cuBLAS 12: the model
would fail at its first matrix product. NVIDIA's nvidia-cublas-cu12 package ships it. Once loaded
by its full path, CTranslate2's lookup by file name finds it in the process.
"""

import sys
from ctypes import CDLL, RTLD_GLOBAL
from importlib.metadata import PackageNotFoundError, distribution

CUBLAS_PACKAGE = "nvidia-cublas-cu12"
CUBLAS_LIBRARIES = {
    "win32": ("nvidia/cublas/bin/cublasLt64_12.dll", "nvidia/cublas/bin/cublas64_12.dll"),
    "linux": ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12"),
}
"""The libraries inside the package per platform, cuBLASLt first: cuBLAS links against it."""
MISSING = (
    "The Whisper models need NVIDIA's cuBLAS 12 on the graphics card, and it is not installed. "
    "Reinstall PyScribe as the README shows, or choose Processor (CPU) as the device in the "
    "transcription settings."
)


def load_cublas(platform: str = sys.platform) -> None:
    """Load cuBLAS 12 into this process; macOS has no CUDA and loads nothing."""
    libraries = CUBLAS_LIBRARIES.get(platform, ())
    if not libraries:
        return
    try:
        package = distribution(CUBLAS_PACKAGE)
    except PackageNotFoundError as error:
        raise RuntimeError(MISSING) from error
    for library in libraries:
        CDLL(str(package.locate_file(library)), mode=RTLD_GLOBAL)
