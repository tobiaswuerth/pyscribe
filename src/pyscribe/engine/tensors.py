"""PyTorch, which only this module imports: the device to compute on and audio as a tensor.

Imported only inside the engine process. Importing it loads the cuDNN that CTranslate2 uses too, so
the engine imports it before the Whisper adapter.
"""

import numpy as np
import numpy.typing as npt
import torch

from pyscribe.domain.transcription import ComputeDevice


def device(choice: ComputeDevice) -> torch.device:
    return torch.device(choice.value)


def waveform(audio: npt.NDArray[np.float32]) -> torch.Tensor:
    """Return mono audio as a tensor of one channel, as pyannote takes it."""
    return torch.from_numpy(audio)[None]


def cuda_available() -> bool:
    return torch.cuda.is_available()


def built_with_cuda() -> bool:
    """Whether this PyTorch is a CUDA build; the CPU build reports no CUDA version."""
    return torch.version.cuda is not None
