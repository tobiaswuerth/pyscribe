# Passing a waveform instead of a path avoids torchcodec, which fails to load its FFmpeg DLLs on
# many Windows machines.

import math
import warnings
from collections.abc import Callable
from functools import partial
from typing import Protocol, override

import numpy as np
import numpy.typing as npt
from pyannote.audio import Audio as AudioReader
from pyannote.audio import Pipeline
from pyannote.audio.core.io import AudioFile
from pyannote.audio.models.embedding.wespeaker import BaseWeSpeakerResNet
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput, SpeakerDiarization
from pyannote.core import Segment, SlidingWindowFeature

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import SpeakerTurn
from pyscribe.domain.transcription import DIARIZATION_REPO
from pyscribe.engine import tensors
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.hardware import Processor
from pyscribe.engine.hub import (
    HUB_ERRORS,
    SPEAKER_MODEL_NAME,
    HuggingFace,
    fetch_speaker_model,
    http_status,
    offline_explained,
)

_ACCESS_HELP = (
    f"Accept the model's terms at https://huggingface.co/{DIARIZATION_REPO}, then set your "
    "Hugging Face token in PyScribe's settings (Speaker separation); when a remote worker "
    "transcribes, set it on the worker computer instead (the HF_TOKEN environment variable). "
    "Or turn off speaker separation in the settings."
)


_LOAD_ERRORS: tuple[type[Exception], ...] = (OSError, ValueError, *HUB_ERRORS)


class DiarizationUnavailableError(UserError):
    pass


def _cause(error: Exception) -> str:
    # The rest of a Hugging Face error is request ids and advice that the text above repeats.
    if (status := http_status(error)) is not None:
        return f"HTTP {status}"
    lines = str(error).strip().splitlines()
    return lines[0][:200] if lines else type(error).__name__


class Hook(Protocol):
    """How pyannote reports its steps: those that take long also with their batches done."""

    def __call__(
        self,
        step: str,
        artefact: object,
        /,
        *,
        file: object = None,
        total: int | None = None,
        completed: int | None = None,
    ) -> object: ...


class _Pipeline(Protocol):
    def to(self, device: tensors.Device) -> "_Pipeline": ...

    def __call__(self, inputs: dict[str, object], hook: Hook) -> object: ...


SEGMENTATION_SHARE = 0.1
"""Of the time speaker finding takes; the embeddings take the rest (3.6 s and 37.5 s of 41 s on
the processor, with one embedding pass per window)."""
_STEPS = {"segmentation": (0.0, SEGMENTATION_SHARE), "embeddings": (SEGMENTATION_SHARE, 1.0)}


def _reporting(on_progress: Callable[[float], None]) -> Hook:
    def hook(
        step: str,
        artefact: object,
        /,
        *,
        file: object = None,
        total: int | None = None,
        completed: int | None = None,
    ) -> None:
        del artefact, file
        band = _STEPS.get(step)
        if band is not None and total and completed is not None:
            start, end = band
            on_progress(start + (end - start) * min(completed / total, 1.0))

    return hook


OVERLAP = 2
"""Speakers in one frame from which pyannote counts it as overlapped speech."""
_PROBE_WARNING = r"std\(\): degrees of freedom is <= 0"
"""What torch says when pyannote finds the shortest audio its network takes, by trying inputs of a
few samples: one frame has no deviation. It says nothing about the user's audio."""


class _Embedding(Protocol):
    @property
    def sample_rate(self) -> int: ...

    @property
    def min_num_samples(self) -> int: ...

    def __call__(
        self, waveforms: tensors.Tensor, masks: tensors.Tensor | None = None
    ) -> npt.NDArray[np.float32]: ...


def _crop(audio: AudioReader, file: AudioFile, window: Segment) -> tensors.Tensor:
    waveform, _ = audio.crop(file, window, mode="pad")
    return waveform


def _shortest_frames(embedding: _Embedding, window_s: float, frames: int) -> int:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_PROBE_WARNING, category=UserWarning)
        samples = embedding.min_num_samples
    return math.ceil(frames * samples / (window_s * embedding.sample_rate))


def _speaker_masks(
    embedding: _Embedding, segmentations: SlidingWindowFeature, *, exclude_overlap: bool
) -> npt.NDArray[np.float32]:
    """Pyannote pools the frames where a speaker speaks alone, or all theirs when too few."""
    data = segmentations.data
    masks = np.nan_to_num(data, nan=0.0).astype(np.float32)
    if not exclude_overlap:
        return masks
    alone = np.nan_to_num(data * (np.sum(data, axis=2, keepdims=True) < OVERLAP), nan=0.0)
    alone = alone.astype(np.float32)
    window_s, frames = segmentations.sliding_window.duration, data.shape[1]
    enough = alone.sum(axis=1) > _shortest_frames(embedding, window_s, frames)
    return np.where(enough[:, None, :], alone, masks)


class PerWindowDiarization(SpeakerDiarization):
    """Run community-1's embedding network once per window for all its speakers.

    pyannote runs the embedding network on each window once for every speaker it may hold (three),
    on the same audio, and pools the frames of one speaker each time: three times the work of one
    pass. Its WeSpeaker networks take the masks of all speakers at once and pool each of them, so
    one pass gives the same embeddings (test_engine_embeddings.py and the real-model tests).
    """

    @override
    def get_embeddings(
        self,
        file: AudioFile,
        binary_segmentations: SlidingWindowFeature,
        exclude_overlap: bool = False,
        hook: Hook | None = None,
    ) -> npt.NDArray[np.float32]:
        if not isinstance(self._embedding.model_, BaseWeSpeakerResNet):
            own = super().get_embeddings(
                file, binary_segmentations, exclude_overlap=exclude_overlap, hook=hook
            )
            return np.asarray(own, dtype=np.float32)
        masks = _speaker_masks(
            self._embedding, binary_segmentations, exclude_overlap=exclude_overlap
        )
        crop = partial(_crop, self._audio, file)
        windows, size = binary_segmentations.sliding_window, self.embedding_batch_size
        total = math.ceil(len(masks) / size)
        if hook is not None:
            hook("embeddings", None, total=total, completed=0)
        found = []
        for done, start in enumerate(range(0, len(masks), size), start=1):
            stop = min(start + size, len(masks))
            waveforms = tensors.stacked([crop(windows[w]) for w in range(start, stop)])
            batch = self._embedding(
                waveforms, tensors.from_array(masks[start:stop].transpose(0, 2, 1))
            )
            found.append(batch)
            if hook is not None:
                hook("embeddings", batch, total=total, completed=done)
        return np.concatenate(found)


_FETCH = partial(fetch_speaker_model, HuggingFace())


class PyannoteDiarizer:
    def __init__(
        self,
        device: Processor,
        report: Report,
        *,
        load_pipeline: Callable[[str], _Pipeline | None] = Pipeline.from_pretrained,
        fetch: Callable[[Report], None] = _FETCH,
    ) -> None:
        try:
            fetch(report)
            with offline_explained(SPEAKER_MODEL_NAME):
                pipeline = load_pipeline(DIARIZATION_REPO)
        except _LOAD_ERRORS as error:
            msg = f"{_ACCESS_HELP}\n(Cannot load {DIARIZATION_REPO}: {_cause(error)})"
            raise DiarizationUnavailableError(msg) from error
        if pipeline is None:
            msg = f"{_ACCESS_HELP}\n(Cannot load {DIARIZATION_REPO}.)"
            raise DiarizationUnavailableError(msg)
        tensors.without_tf32()
        self._device = tensors.device(device)
        self._pipeline = pipeline  # on the processor until it separates speakers
        if type(pipeline) is SpeakerDiarization:
            # from_pretrained makes the class that the model's config names.
            pipeline.__class__ = PerWindowDiarization

    def diarize(self, audio: Audio, on_progress: Callable[[float], None]) -> list[SpeakerTurn]:
        inputs: dict[str, object] = {
            "waveform": tensors.waveform(audio),
            "sample_rate": SAMPLE_RATE,
        }
        with tensors.moved_to(self._pipeline, self._device):
            output = self._pipeline(inputs, hook=_reporting(on_progress))
        if not isinstance(output, DiarizeOutput):
            msg = f"{DIARIZATION_REPO} returned {type(output).__name__}, expected DiarizeOutput."
            raise TypeError(msg)
        return [
            SpeakerTurn(start=float(segment.start), end=float(segment.end), speaker=str(label))
            for segment, _, label in output.exclusive_speaker_diarization.itertracks(
                yield_label=True
            )
        ]
