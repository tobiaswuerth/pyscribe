"""Speaker embeddings of community-1: one pass of the network per window, as pyannote's own loop."""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pytest
import torch
from fake_engine_libs import no_fetch, no_report
from hypothesis import given, settings
from hypothesis import strategies as st
from pyannote.audio import Audio
from pyannote.audio.core.pipeline import Pipeline
from pyannote.audio.models.embedding.wespeaker import BaseWeSpeakerResNet
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
from pyannote.core import SlidingWindow, SlidingWindowFeature

from pyscribe.engine import diarize
from pyscribe.engine.audio_io import SAMPLE_RATE
from pyscribe.engine.hardware import Processor

WINDOW_S = 1.0
STEP_S = 0.5
SPEAKER_MASKS = 3
"""Masks of (windows, speakers, frames), against (windows, frames)."""
PROBE_WARNING = "std(): degrees of freedom is <= 0. Correction should be strictly less than 1."


class FakeEmbedding:
    """Pool a feature of each frame as pyannote's WeSpeaker networks do.

    A weighted mean and mean square over the frames, for each speaker when the masks have a speaker
    dimension.
    """

    sample_rate = SAMPLE_RATE

    def __init__(self, *, pools_per_speaker: bool = True, probe_warning: str = "") -> None:
        self.windows: list[int] = []
        self.model_ = object.__new__(BaseWeSpeakerResNet) if pools_per_speaker else object()
        self._probe_warning = probe_warning

    @property
    def min_num_samples(self) -> int:
        if self._probe_warning:
            warnings.warn(self._probe_warning, UserWarning, stacklevel=2)
        return SAMPLE_RATE // 5

    def __call__(
        self, waveforms: torch.Tensor, masks: torch.Tensor | None = None
    ) -> npt.NDArray[np.float32]:
        assert masks is not None
        self.windows.append(waveforms.shape[0])
        batch, frames = waveforms.shape[0], masks.shape[-1]
        usable = waveforms.shape[-1] // frames * frames
        features = waveforms[:, 0, :usable].reshape(batch, frames, -1).mean(dim=-1)[:, None]
        weights = masks if masks.dim() == SPEAKER_MASKS else masks[:, None]
        total = weights.sum(dim=-1) + 1e-8
        pooled = torch.stack(
            [(features * weights).sum(dim=-1) / total, (features**2 * weights).sum(dim=-1) / total],
            dim=-1,
        )
        return (pooled if masks.dim() == SPEAKER_MASKS else pooled[:, 0]).numpy()


INIT: Callable[[Pipeline], None] = Pipeline.__init__
"""pyannote's own, untyped: sets up the tables its attribute access reads."""


def _pipeline[P: Pipeline](kind: type[P], embedding: FakeEmbedding, batch_size: int) -> P:
    pipeline = object.__new__(kind)
    INIT(pipeline)
    pipeline._embedding = embedding
    pipeline._audio = Audio(sample_rate=SAMPLE_RATE)
    pipeline.embedding_batch_size = batch_size
    return pipeline


def _segmentations(
    rng: np.random.Generator, chunks: int, frames: int, speakers: int
) -> SlidingWindowFeature:
    values = np.array([0.0, 1.0, np.nan])
    data = values[rng.choice(3, p=[0.5, 0.4, 0.1], size=(chunks, frames, speakers))]
    return SlidingWindowFeature(data, SlidingWindow(start=0.0, duration=WINDOW_S, step=STEP_S))


def _audio(rng: np.random.Generator, chunks: int) -> dict[str, object]:
    samples = round((STEP_S * (chunks - 1) + WINDOW_S * 0.8) * SAMPLE_RATE)
    waveform = torch.from_numpy(rng.standard_normal(samples).astype(np.float32))[None]
    return {"waveform": waveform, "sample_rate": SAMPLE_RATE}


@dataclass(frozen=True)
class Case:
    seed: int
    chunks: int
    frames: int
    speakers: int
    batch_size: int
    exclude_overlap: bool


CASES = st.builds(
    Case,
    seed=st.integers(0, 2**32 - 1),
    chunks=st.integers(1, 6),
    frames=st.integers(5, 25),
    speakers=st.integers(1, 3),
    batch_size=st.integers(1, 4),
    exclude_overlap=st.booleans(),
)


@settings(max_examples=60, deadline=None)
@given(case=CASES)
def test_embeddings_per_window_are_the_embeddings_of_pyannotes_own_loop(case: Case) -> None:
    rng = np.random.default_rng(case.seed)
    segmentations = _segmentations(rng, case.chunks, case.frames, case.speakers)
    audio = _audio(rng, case.chunks)
    own = _pipeline(SpeakerDiarization, FakeEmbedding(), case.batch_size)
    per_window = _pipeline(diarize.PerWindowDiarization, FakeEmbedding(), case.batch_size)

    expected = own.get_embeddings(audio, segmentations, exclude_overlap=case.exclude_overlap)
    found = per_window.get_embeddings(audio, segmentations, exclude_overlap=case.exclude_overlap)

    assert found.shape == (case.chunks, case.speakers, 2)
    np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-7)


def test_the_embedding_network_runs_once_per_window_for_all_its_speakers() -> None:
    rng = np.random.default_rng(3)
    segmentations, audio = _segmentations(rng, 6, 10, 3), _audio(rng, 6)
    own, ours = FakeEmbedding(), FakeEmbedding()

    _pipeline(SpeakerDiarization, own, 4).get_embeddings(audio, segmentations)
    _pipeline(diarize.PerWindowDiarization, ours, 4).get_embeddings(audio, segmentations)

    assert sum(own.windows) == 6 * 3
    assert ours.windows == [4, 2]


def test_a_network_that_cannot_pool_per_speaker_keeps_pyannotes_own_loop() -> None:
    rng = np.random.default_rng(4)
    segmentations, audio = _segmentations(rng, 3, 10, 3), _audio(rng, 3)
    embedding = FakeEmbedding(pools_per_speaker=False)

    _pipeline(diarize.PerWindowDiarization, embedding, 32).get_embeddings(audio, segmentations)

    assert embedding.windows == [3 * 3]


def test_the_progress_of_the_embeddings_counts_batches_of_windows() -> None:
    rng = np.random.default_rng(5)
    segmentations, audio = _segmentations(rng, 5, 10, 3), _audio(rng, 5)
    pipeline = _pipeline(diarize.PerWindowDiarization, FakeEmbedding(), 2)
    calls: list[tuple[str, int, int]] = []

    def hook(
        step: str,
        _artefact: object,
        /,
        *,
        file: object = None,
        total: int | None = None,
        completed: int | None = None,
    ) -> None:
        assert file is None
        assert total is not None
        assert completed is not None
        calls.append((step, completed, total))

    pipeline.get_embeddings(audio, segmentations, hook=hook)

    assert calls == [("embeddings", done, math.ceil(5 / 2)) for done in range(4)]


def test_the_probe_for_the_shortest_audio_warns_nobody() -> None:
    """Torch warns while pyannote tries inputs of a few samples: one frame has no deviation."""
    rng = np.random.default_rng(6)
    segmentations, audio = _segmentations(rng, 2, 10, 2), _audio(rng, 2)
    pipeline = _pipeline(
        diarize.PerWindowDiarization, FakeEmbedding(probe_warning=PROBE_WARNING), 4
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.get_embeddings(audio, segmentations, exclude_overlap=True)

    assert caught == []


def test_other_warnings_of_the_probe_still_reach_the_log() -> None:
    rng = np.random.default_rng(7)
    segmentations, audio = _segmentations(rng, 2, 10, 2), _audio(rng, 2)
    embedding = FakeEmbedding(probe_warning="the model is outdated")
    pipeline = _pipeline(diarize.PerWindowDiarization, embedding, 4)

    with pytest.warns(UserWarning, match="the model is outdated"):
        pipeline.get_embeddings(audio, segmentations, exclude_overlap=True)


def test_the_diarizer_runs_community_1_with_one_pass_per_window() -> None:
    loaded = _pipeline(SpeakerDiarization, FakeEmbedding(), 32)

    diarize.PyannoteDiarizer(
        Processor.CPU, no_report, fetch=no_fetch, load_pipeline=lambda _repo: loaded
    )

    assert type(loaded) is diarize.PerWindowDiarization


def test_the_diarizer_leaves_a_pipeline_of_another_kind_as_it_is() -> None:
    class OtherPipeline(SpeakerDiarization):
        pass

    loaded = _pipeline(OtherPipeline, FakeEmbedding(), 32)

    diarize.PyannoteDiarizer(
        Processor.CPU, no_report, fetch=no_fetch, load_pipeline=lambda _repo: loaded
    )

    assert type(loaded) is OtherPipeline
