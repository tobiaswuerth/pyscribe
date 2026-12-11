import importlib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import pytest
import torch
from fake_engine_libs import (
    FakeAsr,
    FakeOnnxAsr,
    FakeSegment,
    FakeWhisperModel,
    FakeWhisperPipeline,
    fake_whisper_libs,
    no_fetch,
    no_report,
)
from huggingface_hub.errors import HfHubHTTPError
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pyannote.core import Annotation, Segment

from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.domain.transcription import DIARIZATION_REPO, ModelPreset, preset
from pyscribe.engine import diarize, parakeet, whisper
from pyscribe.engine.audio_io import SAMPLE_RATE
from pyscribe.engine.hardware import Processor

SECOND = np.zeros(SAMPLE_RATE, dtype=np.float32)


def test_parakeet_loads_int8_on_the_cpu_with_silero_vad() -> None:
    fake = FakeOnnxAsr(FakeAsr([]))
    stages: list[tuple[str, float]] = []

    parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"),
        Processor.CUDA,
        lambda s, f, _stage=None: stages.append((s, f)),
        load=parakeet.asr_loader(fake.load_model, fake.load_vad),
        fetch=no_fetch,
    )

    source = preset("parakeet-cpu").source
    cpu = {"quantization": "int8", "providers": ["CPUExecutionProvider"]}
    assert fake.model_loads == [(source, cpu)]
    assert fake.vad_loads == [("silero", {"providers": ["CPUExecutionProvider"]})]
    assert fake.model.vad_calls == [("vad:silero", 4)]
    assert stages == [("Loading speech model", 0.0)]


def _parakeet(asr: FakeAsr) -> parakeet.ParakeetRecognizer:
    fake = FakeOnnxAsr(asr)
    load = parakeet.asr_loader(fake.load_model, fake.load_vad)
    return parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"), Processor.CPU, lambda *_: None, load=load, fetch=no_fetch
    )


def test_parakeet_turns_token_segments_into_words_and_reports_progress() -> None:
    segments = [
        FakeSegment(0.0, 1.0, [" Hallo", " Welt"], [0.0, 0.5]),
        FakeSegment(1.0, 2.0, None, None),
        FakeSegment(2.0, 8.0, [" Schluss"], [0.25]),
    ]
    asr = FakeAsr(segments)
    recognizer = _parakeet(asr)
    audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    progress: list[float] = []

    words = recognizer.transcribe(audio, "de", progress.append)

    assert words == [
        Word(start=0.0, end=0.5, text="Hallo"),
        Word(start=0.5, end=1.0, text="Welt"),
        Word(start=2.25, end=4.0, text="Schluss"),
    ]
    assert progress == [0.25, 0.5, 1.0]
    assert asr.calls == [(audio, SAMPLE_RATE)]


def test_parakeet_spreads_the_words_of_a_segment_without_timestamps_over_the_segment() -> None:
    segments = [
        FakeSegment(0.0, 1.0, [" Hallo", " Welt"], None),
        FakeSegment(1.0, 2.0, None, [0.5]),
        FakeSegment(2.0, 3.0, [" Schluss"], [0.1, 0.2]),
    ]
    recognizer = _parakeet(FakeAsr(segments))

    words = recognizer.transcribe(
        np.zeros(3 * SAMPLE_RATE, dtype=np.float32), "de", lambda _f: None
    )

    assert words == [
        Word(start=0.0, end=0.5, text="Hallo"),
        Word(start=0.5, end=1.0, text="Welt"),
        Word(start=2.0, end=3.0, text="Schluss"),
    ]


def test_parakeet_does_not_run_on_empty_audio() -> None:
    asr = FakeAsr([FakeSegment(0.0, 1.0, [" x"], [0.0])])
    recognizer = _parakeet(asr)

    assert recognizer.transcribe(np.zeros(0, dtype=np.float32), "de", lambda _f: None) == []
    assert asr.calls == []


@pytest.mark.parametrize(
    ("device", "compute_type", "batch"),
    [(Processor.CUDA, "float16", 16), (Processor.CPU, "int8", 4)],
)
def test_whisper_loads_the_model_for_the_device_and_returns_timed_words(
    device: Processor, compute_type: str, batch: int
) -> None:
    converted: list[tuple[ModelPreset, object]] = []
    created: list[FakeWhisperPipeline] = []
    stages: list[tuple[str, float]] = []
    german = preset("german-turbo")

    recognizer = whisper.WhisperRecognizer(
        german,
        device,
        lambda s, f, _stage=None: stages.append((s, f)),
        libs=fake_whisper_libs(converted, created),
    )
    (pipeline,) = created
    pipeline.segments = [
        FakeSegment(0.0, 1.0, words=[SimpleNamespace(start=0.0, end=0.5, word=" Hallo")]),
        FakeSegment(1.0, 2.0, words=None),
        FakeSegment(2.0, 8.0, words=[SimpleNamespace(start=2.5, end=3.0, word=" Welt")]),
    ]
    audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    progress: list[float] = []
    words = recognizer.transcribe(audio, "de", progress.append)

    assert [wanted for wanted, _ in converted] == [german]
    assert pipeline.model == FakeWhisperModel(f"/models/{german.id}", device.value, compute_type)
    assert stages == []
    assert pipeline.calls == [
        (audio, {"language": "de", "batch_size": batch, "word_timestamps": True})
    ]
    assert words == [
        Word(start=0.0, end=0.5, text=" Hallo"),
        Word(start=2.5, end=3.0, text=" Welt"),
    ]
    assert progress == [0.25, 0.5, 1.0]


def test_whisper_stays_quiet_when_the_model_needs_no_conversion() -> None:
    stages: list[tuple[str, float]] = []

    whisper.WhisperRecognizer(
        preset("multilingual-large-v3"),
        Processor.CPU,
        lambda s, f, _stage=None: stages.append((s, f)),
        libs=fake_whisper_libs([], []),
    )

    assert stages == []


def test_whisper_does_not_run_on_empty_audio() -> None:
    created: list[FakeWhisperPipeline] = []
    recognizer = whisper.WhisperRecognizer(
        preset("german-turbo"),
        Processor.CPU,
        lambda *_: None,
        libs=fake_whisper_libs([], created),
    )

    assert recognizer.transcribe(np.zeros(0, dtype=np.float32), "de", lambda _f: None) == []
    assert created[0].calls == []


def test_whisper_loads_cublas_12_before_the_model_on_the_gpu_only() -> None:
    events: list[str] = []

    def model(path: str, /, *, device: str, compute_type: str) -> FakeWhisperModel:
        events.append(f"model on {device}")
        return FakeWhisperModel(path, device, compute_type)

    libs = fake_whisper_libs([], [], load_cublas=lambda: events.append("cuBLAS 12"), model=model)
    for device in (Processor.CUDA, Processor.CPU):
        whisper.WhisperRecognizer(preset("german-turbo"), device, lambda *_: None, libs=libs)

    assert events == ["cuBLAS 12", "model on cuda", "model on cpu"]


def test_conversion_writes_ctranslate2_model_tokenizer_and_preprocessor(tmp_path: Path) -> None:
    log: list[tuple[str, object]] = []

    class Converter:
        def __init__(self, repo: str, *, load_as_float16: bool) -> None:
            log.append(("converter", (repo, load_as_float16)))

        def convert(self, out: str, **options: object) -> str:
            log.append(("convert", (out, options)))
            return out

    class Tokenizer:
        @staticmethod
        def from_pretrained(repo: str) -> "Tokenizer":
            log.append(("tokenizer", repo))
            return Tokenizer()

        def save_pretrained(self, out: str) -> None:
            log.append(("tokenizer saved", out))

    class Extractor:
        @staticmethod
        def from_pretrained(repo: str) -> "Extractor":
            log.append(("extractor", repo))
            return Extractor()

        def to_json_file(self, out: str) -> None:
            log.append(("extractor saved", out))

    whisper.convert_whisper(
        "example/whisper-fine-tune",
        tmp_path,
        converter=Converter,
        tokenizer=Tokenizer.from_pretrained,
        extractor=Extractor.from_pretrained,
    )

    assert log == [
        ("converter", ("example/whisper-fine-tune", True)),
        ("convert", (str(tmp_path), {"quantization": "float16", "force": True})),
        ("tokenizer", "example/whisper-fine-tune"),
        ("tokenizer saved", str(tmp_path)),
        ("extractor", "example/whisper-fine-tune"),
        ("extractor saved", str(tmp_path / "preprocessor_config.json")),
    ]


class FakePipeline:
    def __init__(self, result: object, steps: tuple[tuple[str, int, int], ...] = ()) -> None:
        self.result = result
        self.steps = steps
        self.devices: list[torch.device] = []
        self.inputs: list[dict[str, object]] = []

    def to(self, device: torch.device) -> "FakePipeline":
        self.devices.append(device)
        return self

    def __call__(self, inputs: dict[str, object], hook: diarize.Hook) -> object:
        self.inputs.append(inputs)
        for step, completed, total in self.steps:
            hook(step, None, file=inputs, completed=completed, total=total)
            hook("speaker_counting", 2, file=inputs)
        return self.result


def test_pyannote_reads_the_engines_telemetry_setting_as_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pyscribe.engine sets PYANNOTE_METRICS_ENABLED to "0" (see test_engine_privacy.py)."""
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "0")

    assert importlib.import_module("pyannote.audio.telemetry.metrics").is_metrics_enabled() is False


def _loading(
    outcome: FakePipeline | Exception | None,
) -> tuple[list[str], Callable[[str], FakePipeline | None]]:
    repos: list[str] = []

    def from_pretrained(repo: str) -> FakePipeline | None:
        repos.append(repo)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return repos, from_pretrained


def _diarization(tracks: list[tuple[float, float, str]]) -> DiarizeOutput:
    annotation = Annotation()
    for start, end, label in tracks:
        annotation[Segment(start, end)] = label
    return DiarizeOutput(speaker_diarization=annotation, exclusive_speaker_diarization=annotation)


def _ignore(fraction: float) -> None:
    del fraction


class _Stranger:
    pass


def test_diarizer_returns_the_exclusive_turns_of_the_model() -> None:
    tracks = [(0.0, 1.5, "SPEAKER_01"), (1.5, 4.0, "SPEAKER_00")]
    pipeline = FakePipeline(_diarization(tracks))
    repos, load = _loading(pipeline)
    audio = np.full(SAMPLE_RATE, 0.5, dtype=np.float32)

    turns = diarize.PyannoteDiarizer(
        Processor.CPU, no_report, fetch=no_fetch, load_pipeline=load
    ).diarize(audio, _ignore)

    assert repos == [DIARIZATION_REPO]
    assert pipeline.devices == [torch.device("cpu")]
    (inputs,) = pipeline.inputs
    assert inputs["sample_rate"] == SAMPLE_RATE
    waveform = inputs["waveform"]
    assert isinstance(waveform, torch.Tensor)
    assert waveform.shape == (1, SAMPLE_RATE)
    assert float(waveform[0, 0]) == 0.5
    assert turns == [
        SpeakerTurn(start=0.0, end=1.5, speaker="SPEAKER_01"),
        SpeakerTurn(start=1.5, end=4.0, speaker="SPEAKER_00"),
    ]


def test_diarizer_reports_how_far_its_segmentation_and_embeddings_are() -> None:
    steps = (
        ("segmentation", 0, 0),
        ("segmentation", 16, 32),
        ("segmentation", 40, 32),
        ("embeddings", 5, 10),
    )
    pipeline = FakePipeline(_diarization([(0.0, 1.0, "SPEAKER_00")]), steps)
    _, load = _loading(pipeline)
    fractions: list[float] = []

    diarize.PyannoteDiarizer(Processor.CPU, no_report, fetch=no_fetch, load_pipeline=load).diarize(
        SECOND, fractions.append
    )

    share = diarize.SEGMENTATION_SHARE
    assert fractions == [
        pytest.approx(share / 2),
        pytest.approx(share),
        pytest.approx(share + (1 - share) / 2),
    ]


def test_diarizer_rejects_unexpected_model_output() -> None:
    _, load = _loading(FakePipeline(_Stranger()))
    diarizer = diarize.PyannoteDiarizer(
        Processor.CPU, no_report, fetch=no_fetch, load_pipeline=load
    )

    with pytest.raises(TypeError, match=r"returned _Stranger, expected DiarizeOutput"):
        diarizer.diarize(SECOND, _ignore)


def _hub_error() -> HfHubHTTPError:
    response = httpx2.Response(403, request=httpx2.Request("GET", "https://huggingface.co/api"))
    return HfHubHTTPError("forbidden", response=response)


_RAW_DUMP = OSError(
    "401 Client Error. (Request ID: Root=1-abc)\nCannot access gated repo for url https://x\n"
    "Access to model is restricted. Please log in."
)


@pytest.mark.parametrize(
    ("error", "cause"),
    [
        (OSError("offline"), "offline"),
        (ValueError("bad token"), "bad token"),
        (_hub_error(), "HTTP 403"),
        (_RAW_DUMP, "401 Client Error. (Request ID: Root=1-abc)"),
    ],
    ids=["os", "value", "hub", "raw dump"],
)
def test_diarizer_explains_how_to_get_access_when_loading_fails(
    error: Exception, cause: str
) -> None:
    _, load = _loading(error)

    with pytest.raises(diarize.DiarizationUnavailableError) as raised:
        diarize.PyannoteDiarizer(Processor.CPU, no_report, fetch=no_fetch, load_pipeline=load)

    message = str(raised.value)
    assert message.startswith("Accept the model's terms")
    assert message.endswith(f"(Cannot load {DIARIZATION_REPO}: {cause})")
    assert "Request ID: Root=1-abc)\n" not in message
    assert "Cannot access gated repo" not in message
    assert "token in PyScribe's settings (Speaker separation)" in message
    assert "on the worker computer" in message
    assert "hf auth login" not in message
    assert "uv run" not in message
    assert raised.value.__cause__ is error


def test_diarizer_explains_how_to_get_access_when_the_model_is_withheld() -> None:
    _, load = _loading(None)

    with pytest.raises(diarize.DiarizationUnavailableError, match="Accept the model's terms"):
        diarize.PyannoteDiarizer(Processor.CPU, no_report, fetch=no_fetch, load_pipeline=load)
