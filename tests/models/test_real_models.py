"""The model adapters against the real libraries, on the CPU with the smallest models.

The other tests run the adapters against fakes, so a changed keyword, return type or output class
in faster-whisper, CTranslate2, onnx-asr or pyannote would pass them. These tests fail instead.
Run with `nox -s models`; the weekly workflow runs them at the newest versions. They download
about 0.8 GB into PYSCRIBE_TEST_MODELS_CACHE (see conftest.py) and need no Hugging Face token.
"""

import math
from functools import partial
from pathlib import Path

import huggingface_hub
import numpy as np
import pytest
import torch
from faster_whisper import WhisperModel
from pyannote.audio.models.embedding.wespeaker import BaseWeSpeakerResNet
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pyannote.audio.pipelines.speaker_verification import (
    PretrainedSpeakerEmbedding,
    PyannoteAudioPretrainedSpeakerEmbedding,
)
from pyannote.core import Annotation, Segment

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import (
    DIARIZATION_FILES,
    DIARIZATION_REPO,
    PRESETS,
    AsrEngine,
    ModelPreset,
    preset,
)
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.diarize import DiarizationUnavailableError, PyannoteDiarizer
from pyscribe.engine.hardware import Processor
from pyscribe.engine.hub import download_files
from pyscribe.engine.parakeet import ParakeetRecognizer
from pyscribe.engine.whisper import WhisperRecognizer, convert_whisper

CLIP_SECONDS = 3
TINY_WHISPER = ModelPreset(
    id="tiny",
    label="Tiny Whisper",
    name="Tiny Whisper",
    engine=AsrEngine.WHISPER,
    source="Systran/faster-whisper-tiny",
    files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
    languages=("en",),
    download_gb=0.08,
)
TINY_CHECKPOINT = "hf-internal-testing/tiny-random-WhisperForConditionalGeneration"
PARAKEET = preset("english-parakeet")
COMMUNITY_EMBEDDING = "pyannote/wespeaker-voxceleb-resnet34-LM"
"""The network inside community-1, which is gated; this copy is not."""
SEGMENTATION_FRAMES = 589
"""Of a 10 s window: what the speaker masks of community-1 have."""
SPEAKING = 0.4


@pytest.fixture(autouse=True)
def _progress_bars_start_no_thread_that_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tqdm.std.tqdm.monitor_interval", 0)


def _clip() -> Audio:
    t = np.arange(CLIP_SECONDS * SAMPLE_RATE) / SAMPLE_RATE
    voice = sum(np.sin(2 * math.pi * 120 * k * t) / k for k in range(1, 12))
    syllables = 0.5 + 0.5 * np.sin(2 * math.pi * 4 * t)
    return (0.3 * voice * syllables / 3).astype(np.float32)


def _transcribe(recognizer: WhisperRecognizer | ParakeetRecognizer) -> list[Word]:
    progress: list[float] = []
    words = recognizer.transcribe(_clip(), "en", progress.append)
    assert all(0.0 <= value <= 1.0 for value in progress)
    return words


def _assert_words(words: list[Word]) -> None:
    assert all(isinstance(word, Word) for word in words)
    assert all(0.0 <= word.start <= word.end <= CLIP_SECONDS + 1 for word in words)
    assert [w.start for w in words] == sorted(w.start for w in words)


def test_whisper_adapter_transcribes_with_the_real_faster_whisper() -> None:
    recognizer = WhisperRecognizer(TINY_WHISPER, Processor.CPU, lambda *_: None)

    _assert_words(_transcribe(recognizer))


def test_whisper_adapter_answers_silence_with_no_words() -> None:
    recognizer = WhisperRecognizer(TINY_WHISPER, Processor.CPU, lambda *_: None)

    silence = np.zeros(CLIP_SECONDS * SAMPLE_RATE, dtype=np.float32)

    assert recognizer.transcribe(silence, "en", lambda _: None) == []


def test_a_transformers_checkpoint_converts_to_a_model_faster_whisper_loads(
    tmp_path: Path,
) -> None:
    converted = tmp_path / "converted"
    converted.mkdir()

    convert_whisper(TINY_CHECKPOINT, converted)

    names = {path.name for path in converted.iterdir()}
    assert {"model.bin", "tokenizer.json", "preprocessor_config.json"} <= names
    WhisperModel(str(converted), device="cpu", compute_type="int8")


def test_parakeet_adapter_transcribes_with_the_real_onnx_asr() -> None:
    recognizer = ParakeetRecognizer(PARAKEET, Processor.CPU, lambda *_: None)

    _assert_words(_transcribe(recognizer))


class _FixedPipeline:
    def __init__(self, output: DiarizeOutput) -> None:
        self._output = output

    def to(self, device: torch.device) -> "_FixedPipeline":
        del device
        return self

    def __call__(self, inputs: dict[str, object], hook: object) -> object:
        del inputs, hook
        return self._output


def test_diarization_output_has_the_fields_the_adapter_reads() -> None:
    annotation = Annotation()
    annotation[Segment(0.5, 2.0)] = "SPEAKER_00"
    output = DiarizeOutput(speaker_diarization=annotation, exclusive_speaker_diarization=annotation)

    diarizer = PyannoteDiarizer(
        Processor.CPU,
        lambda *_: None,
        fetch=lambda _report: None,
        load_pipeline=lambda _repo: _FixedPipeline(output),
    )

    [turn] = diarizer.diarize(_clip(), lambda _fraction: None)
    assert (turn.start, turn.end, turn.speaker) == (0.5, 2.0, "SPEAKER_00")


def test_loading_the_gated_pipeline_without_a_token_raises_what_the_adapter_catches() -> None:
    with pytest.raises(DiarizationUnavailableError, match="Accept the model's terms"):
        PyannoteDiarizer(Processor.CPU, lambda *_: None)


def test_the_embedding_network_pools_the_speakers_of_a_window_as_one_at_a_time() -> None:
    """What PerWindowDiarization relies on: one pass for all speakers of a window."""
    embedding = PretrainedSpeakerEmbedding(COMMUNITY_EMBEDDING, device=torch.device("cpu"))
    rng = np.random.default_rng(0)
    waveforms = torch.from_numpy(rng.standard_normal((2, 1, 10 * SAMPLE_RATE)).astype(np.float32))
    speaking = rng.random((2, 3, SEGMENTATION_FRAMES)) < SPEAKING
    masks = torch.from_numpy(speaking.astype(np.float32))

    together = embedding(waveforms, masks=masks)
    apart = np.stack([embedding(waveforms, masks=masks[:, s]) for s in range(3)], axis=1)

    assert isinstance(embedding, PyannoteAudioPretrainedSpeakerEmbedding)
    assert isinstance(embedding.model_, BaseWeSpeakerResNet)
    assert together.shape == apart.shape
    np.testing.assert_allclose(together, apart, rtol=1e-4, atol=1e-5)


def test_a_download_from_the_hub_reports_its_bytes_until_done(tmp_path: Path) -> None:
    fractions: list[float] = []
    snapshot = partial(huggingface_hub.snapshot_download, cache_dir=tmp_path)

    download_files(TINY_CHECKPOINT, ("pytorch_model.bin",), fractions.append, snapshot=snapshot)

    assert fractions
    assert fractions[-1] == 1.0
    assert next(tmp_path.rglob("pytorch_model.bin")).stat().st_size > 0


@pytest.mark.parametrize(
    ("repo", "files"),
    [
        *((p.cache_repo or p.source, p.files) for p in PRESETS),
        (DIARIZATION_REPO, DIARIZATION_FILES),
    ],
)
def test_a_repo_still_holds_every_file_pyscribe_downloads_of_it(
    repo: str, files: tuple[str, ...]
) -> None:
    assert set(files) - set(huggingface_hub.list_repo_files(repo)) == set()
