# Imported only inside the engine process. Importing it loads the cuDNN that CTranslate2 uses too,
# so the engine imports it before the Whisper adapter.

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch

from pyscribe.engine.hardware import Processor

Device = torch.device
Tensor = torch.Tensor
_PROCESSOR = torch.device("cpu")


class _Movable(Protocol):
    def to(self, device: Device, /) -> object: ...


@contextmanager
def moved_to(model: _Movable, device: Device) -> Iterator[None]:
    if device == _PROCESSOR:
        yield
        return
    try:
        model.to(device)
        yield
    finally:
        model.to(_PROCESSOR)
        # torch keeps freed memory for itself; other models need it.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        else:  # Apple's, the one other device a model moves to
            torch.mps.empty_cache()


def stacked(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(list(tensors))


def from_array(array: npt.NDArray[np.float32]) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(array))


def device(choice: Processor) -> Device:
    return torch.device(choice.value)


def waveform(audio: npt.NDArray[np.float32]) -> torch.Tensor:
    """Pyannote takes a tensor of one channel."""
    return torch.from_numpy(audio)[None]


def cuda_available() -> bool:
    return torch.cuda.is_available()


def mps_available() -> bool:
    return torch.backends.mps.is_available()


def without_tf32() -> None:
    # torch turns TF32 on for cuDNN; pyannote turns it off, as it lowers its accuracy, and warns.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def built_with_cuda() -> bool:
    # The CPU build reports no CUDA version.
    return torch.version.cuda is not None
