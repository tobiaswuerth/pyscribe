# Imported only inside the engine process. Importing it loads the cuDNN that CTranslate2 uses too,
# so the engine imports it before the Whisper adapter.

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch

from pyscribe.engine.hardware import Processor

Device = torch.device
Tensor = torch.Tensor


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


def built_with_cuda() -> bool:
    # The CPU build reports no CUDA version.
    return torch.version.cuda is not None
