# CTranslate2's wheels are built for CUDA 12 only. `--torch-backend auto` installs torch for the
# newest CUDA the driver runs, CUDA 13 on current drivers, which brings no cuBLAS 12: the model
# would fail at its first matrix product. NVIDIA's nvidia-cublas-cu12 package ships it. Once loaded
# by its full path, CTranslate2's lookup by file name finds it in the process.

import sys
from collections.abc import Callable
from ctypes import CDLL, RTLD_GLOBAL
from importlib.metadata import Distribution, PackageNotFoundError, distribution

from pyscribe.domain.errors import UserError

CUBLAS_PACKAGE = "nvidia-cublas-cu12"
CUBLAS_LIBRARIES = {
    "win32": ("nvidia/cublas/bin/cublasLt64_12.dll", "nvidia/cublas/bin/cublas64_12.dll"),
    "linux": ("nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cublas/lib/libcublas.so.12"),
}
"""cuBLASLt comes first: cuBLAS links against it."""
_FIX = (
    "Reinstall PyScribe as the README shows, or choose Processor (CPU) as the device in the "
    "transcription settings."
)
MISSING = (
    "The Whisper models need NVIDIA's cuBLAS 12 on the graphics card, and it is not installed. "
    + _FIX
)
UNLOADABLE = "NVIDIA's cuBLAS 12 is installed but cannot be loaded ({library}: {error}). " + _FIX


def load_cublas(
    platform: str = sys.platform,
    *,
    find: Callable[[str], Distribution] = distribution,
    load: Callable[[str, int], object] = CDLL,
) -> None:
    # macOS has no CUDA and loads nothing.
    libraries = CUBLAS_LIBRARIES.get(platform, ())
    if not libraries:
        return
    try:
        package = find(CUBLAS_PACKAGE)
    except PackageNotFoundError as error:
        raise UserError(MISSING) from error
    for library in libraries:
        path = str(package.locate_file(library))
        try:
            load(path, RTLD_GLOBAL)
        except OSError as error:
            raise UserError(UNLOADABLE.format(library=path, error=error)) from error
