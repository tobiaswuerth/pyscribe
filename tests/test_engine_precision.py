import warnings
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from fake_engine_libs import no_fetch, no_report
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pyannote.audio.utils.reproducibility import fix_reproducibility
from pyannote.core import Annotation

from pyscribe.engine import diarize
from pyscribe.engine.audio_io import SAMPLE_RATE
from pyscribe.engine.hardware import Processor


@pytest.fixture
def tf32_as_torch_starts() -> Iterator[None]:
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    yield
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.backends.cudnn.allow_tf32 = cudnn


class _CheckingPipeline:
    def to(self, device: torch.device) -> "_CheckingPipeline":
        del device
        return self

    def __call__(self, inputs: dict[str, object], hook: diarize.Hook) -> DiarizeOutput:
        del inputs, hook
        fix_reproducibility(torch.device("cuda"))
        return DiarizeOutput(
            speaker_diarization=Annotation(), exclusive_speaker_diarization=Annotation()
        )


def _ignore(fraction: float) -> None:
    del fraction


@pytest.mark.usefixtures("tf32_as_torch_starts")
def test_speakers_are_separated_without_tf32_and_without_pyannotes_warning() -> None:
    diarizer = diarize.PyannoteDiarizer(
        Processor.CPU, no_report, fetch=no_fetch, load_pipeline=lambda _repo: _CheckingPipeline()
    )

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        diarizer.diarize(np.zeros(SAMPLE_RATE, dtype=np.float32), _ignore)

    assert [str(w.message) for w in seen] == []
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == (
        False,
        False,
    )
