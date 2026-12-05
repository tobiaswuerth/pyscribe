"""The model adapters against fake libraries: what they pass in and what they return."""

import importlib
from collections.abc import Iterator
from dataclasses import dataclass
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
)
from huggingface_hub.errors import HfHubHTTPError

from pyscribe.domain.transcript import SpeakerTurn, Word
from pyscribe.domain.transcription import DIARIZATION_REPO, ComputeDevice, ModelPreset, preset
from pyscribe.engine import diarize, parakeet, whisper
from pyscribe.engine.audio_io import SAMPLE_RATE

SECOND = np.zeros(SAMPLE_RATE, dtype=np.float32)


# --- Parakeet -------------------------------------------------------------------------------


def test_parakeet_loads_int8_on_the_cpu_with_silero_vad(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeOnnxAsr(FakeAsr([]))
    monkeypatch.setattr(parakeet, "onnx_asr", fake)
    stages: list[tuple[str, float]] = []

    parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"), ComputeDevice.CUDA, lambda s, f: stages.append((s, f))
    )

    source = preset("parakeet-cpu").source
    cpu = {"quantization": "int8", "providers": ["CPUExecutionProvider"]}
    assert fake.model_loads == [(source, cpu)]
    assert fake.vad_loads == [("silero", {"providers": ["CPUExecutionProvider"]})]
    assert fake.model.vad_calls == [("vad:silero", 4)]
    assert stages == [("Loading speech model", 0.0)]


def test_parakeet_turns_token_segments_into_words_and_reports_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    segments = [
        FakeSegment(0.0, 1.0, [" Hallo", " Welt"], [0.0, 0.5]),
        FakeSegment(1.0, 2.0, None, None),
        FakeSegment(2.0, 8.0, [" Schluss"], [0.25]),
    ]
    asr = FakeAsr(segments)
    monkeypatch.setattr(parakeet, "onnx_asr", FakeOnnxAsr(asr))
    recognizer = parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"), ComputeDevice.CPU, lambda _s, _f: None
    )
    audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    progress: list[float] = []

    words = recognizer.transcribe(audio, "de", progress.append)

    assert words == [
        Word(start=0.0, end=0.5, text="Hallo"),
        Word(start=0.5, end=1.0, text="Welt"),
        Word(start=2.25, end=8.0, text="Schluss"),
    ]
    assert progress == [0.25, 0.5, 1.0]  # the last segment ends after the audio: capped
    assert asr.calls == [(audio, SAMPLE_RATE)]


def test_parakeet_does_not_run_on_empty_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    asr = FakeAsr([FakeSegment(0.0, 1.0, [" x"], [0.0])])
    monkeypatch.setattr(parakeet, "onnx_asr", FakeOnnxAsr(asr))
    recognizer = parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"), ComputeDevice.CPU, lambda _s, _f: None
    )

    assert recognizer.transcribe(np.zeros(0, dtype=np.float32), "de", lambda _f: None) == []
    assert asr.calls == []


# --- Whisper --------------------------------------------------------------------------------


def _fake_whisper(
    monkeypatch: pytest.MonkeyPatch, converted: list[tuple[ModelPreset, object]]
) -> list[FakeWhisperPipeline]:
    """Fake faster-whisper; returns the pipelines the adapter creates, in order."""
    created: list[FakeWhisperPipeline] = []

    def pipeline(model: FakeWhisperModel) -> FakeWhisperPipeline:
        created.append(FakeWhisperPipeline(model))
        return created[-1]

    def ensure_converted(wanted: ModelPreset, convert: object) -> str:
        converted.append((wanted, convert))
        return f"/models/{wanted.id}"

    monkeypatch.setattr(whisper, "WhisperModel", FakeWhisperModel)
    monkeypatch.setattr(whisper, "BatchedInferencePipeline", pipeline)
    monkeypatch.setattr(whisper, "ensure_converted", ensure_converted)
    return created


@pytest.mark.parametrize(
    ("device", "compute_type", "batch"),
    [(ComputeDevice.CUDA, "float16", 16), (ComputeDevice.CPU, "int8", 4)],
)
def test_whisper_loads_the_model_for_the_device_and_returns_timed_words(
    monkeypatch: pytest.MonkeyPatch, device: ComputeDevice, compute_type: str, batch: int
) -> None:
    converted: list[tuple[ModelPreset, object]] = []
    created = _fake_whisper(monkeypatch, converted)
    stages: list[tuple[str, float]] = []
    german = preset("german-turbo")

    recognizer = whisper.WhisperRecognizer(german, device, lambda s, f: stages.append((s, f)))
    (pipeline,) = created
    pipeline.segments = [
        FakeSegment(0.0, 1.0, words=[SimpleNamespace(start=0.0, end=0.5, word=" Hallo")]),
        FakeSegment(1.0, 2.0, words=None),
        FakeSegment(2.0, 8.0, words=[SimpleNamespace(start=2.5, end=3.0, word=" Welt")]),
    ]
    audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    progress: list[float] = []
    words = recognizer.transcribe(audio, "de", progress.append)

    assert converted == [(german, whisper.convert_whisper)]
    assert pipeline.model == FakeWhisperModel(f"/models/{german.id}", device.value, compute_type)
    assert stages == [("Preparing model (first use downloads and converts it)", 0.0)]
    assert pipeline.calls == [
        (audio, {"language": "de", "batch_size": batch, "word_timestamps": True})
    ]
    assert words == [
        Word(start=0.0, end=0.5, text=" Hallo"),
        Word(start=2.5, end=3.0, text=" Welt"),
    ]
    assert progress == [0.25, 0.5, 1.0]


def test_whisper_stays_quiet_when_the_model_needs_no_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_whisper(monkeypatch, [])
    stages: list[tuple[str, float]] = []

    whisper.WhisperRecognizer(
        preset("multilingual-large-v3"), ComputeDevice.CPU, lambda s, f: stages.append((s, f))
    )

    assert stages == []


def test_whisper_does_not_run_on_empty_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    created = _fake_whisper(monkeypatch, [])
    recognizer = whisper.WhisperRecognizer(
        preset("german-turbo"), ComputeDevice.CPU, lambda _s, _f: None
    )

    assert recognizer.transcribe(np.zeros(0, dtype=np.float32), "de", lambda _f: None) == []
    assert created[0].calls == []


def test_whisper_loads_cublas_12_before_the_model_on_the_gpu_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_whisper(monkeypatch, [])
    events: list[str] = []

    def model(path: str, device: str, compute_type: str) -> FakeWhisperModel:
        events.append(f"model on {device}")
        return FakeWhisperModel(path, device, compute_type)

    monkeypatch.setattr(whisper, "load_cublas", lambda: events.append("cuBLAS 12"))
    monkeypatch.setattr(whisper, "WhisperModel", model)
    for device in (ComputeDevice.CUDA, ComputeDevice.CPU):
        whisper.WhisperRecognizer(preset("german-turbo"), device, lambda _s, _f: None)

    assert events == ["cuBLAS 12", "model on cuda", "model on cpu"]


def test_conversion_writes_ctranslate2_model_tokenizer_and_preprocessor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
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

    monkeypatch.setattr(
        whisper,
        "ctranslate2",
        SimpleNamespace(converters=SimpleNamespace(TransformersConverter=Converter)),
    )
    monkeypatch.setattr(whisper, "WhisperTokenizer", Tokenizer)
    monkeypatch.setattr(whisper, "WhisperFeatureExtractor", Extractor)

    whisper.convert_whisper("example/whisper-fine-tune", tmp_path)

    assert log == [
        ("converter", ("example/whisper-fine-tune", True)),
        ("convert", (str(tmp_path), {"quantization": "float16", "force": True})),
        ("tokenizer", "example/whisper-fine-tune"),
        ("tokenizer saved", str(tmp_path)),
        ("extractor", "example/whisper-fine-tune"),
        ("extractor saved", str(tmp_path / "preprocessor_config.json")),
    ]


# --- Diarization ----------------------------------------------------------------------------


class FakePipeline:
    def __init__(self, result: object) -> None:
        self.result = result
        self.devices: list[torch.device] = []
        self.inputs: list[dict[str, object]] = []

    def to(self, device: torch.device) -> "FakePipeline":
        self.devices.append(device)
        return self

    def __call__(self, inputs: dict[str, object]) -> object:
        self.inputs.append(inputs)
        return self.result


def test_pyannote_reads_the_engines_telemetry_setting_as_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pyscribe.engine sets PYANNOTE_METRICS_ENABLED to "0" (see test_engine_privacy.py)."""
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "0")

    assert importlib.import_module("pyannote.audio.telemetry.metrics").is_metrics_enabled() is False


def _pipeline_loading(monkeypatch: pytest.MonkeyPatch, outcome: object | Exception) -> list[str]:
    repos: list[str] = []

    def from_pretrained(repo: str) -> object:
        repos.append(repo)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(diarize, "Pipeline", SimpleNamespace(from_pretrained=from_pretrained))
    return repos


class _Annotation:
    """The part of pyannote's Annotation the adapter reads."""

    def __init__(self, tracks: list[tuple[float, float, str]]) -> None:
        self._tracks = tracks

    def itertracks(self, *, yield_label: bool) -> Iterator[tuple[SimpleNamespace, str, str]]:
        assert yield_label
        for start, end, label in self._tracks:
            yield SimpleNamespace(start=start, end=end), "track", label


@dataclass
class _DiarizeOutput:
    exclusive_speaker_diarization: _Annotation


class _Stranger:
    pass


def test_diarizer_returns_the_exclusive_turns_of_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracks = [(0.0, 1.5, "SPEAKER_01"), (1.5, 4.0, "SPEAKER_00")]
    pipeline = FakePipeline(_DiarizeOutput(_Annotation(tracks)))
    repos = _pipeline_loading(monkeypatch, pipeline)
    monkeypatch.setattr(diarize, "DiarizeOutput", _DiarizeOutput)
    audio = np.full(SAMPLE_RATE, 0.5, dtype=np.float32)

    turns = diarize.PyannoteDiarizer(ComputeDevice.CPU).diarize(audio)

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


def test_diarizer_rejects_unexpected_model_output(monkeypatch: pytest.MonkeyPatch) -> None:
    _pipeline_loading(monkeypatch, FakePipeline(_Stranger()))
    monkeypatch.setattr(diarize, "DiarizeOutput", _DiarizeOutput)
    diarizer = diarize.PyannoteDiarizer(ComputeDevice.CPU)

    with pytest.raises(TypeError, match=r"returned _Stranger, expected DiarizeOutput"):
        diarizer.diarize(SECOND)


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
    monkeypatch: pytest.MonkeyPatch, error: Exception, cause: str
) -> None:
    _pipeline_loading(monkeypatch, error)

    with pytest.raises(diarize.DiarizationUnavailableError) as raised:
        diarize.PyannoteDiarizer(ComputeDevice.CPU)

    message = str(raised.value)
    assert message.startswith("Accept the model's terms")  # the advice first, then the cause
    assert message.endswith(f"(Cannot load {DIARIZATION_REPO}: {cause})")
    assert "Request ID: Root=1-abc)\n" not in message
    assert "Cannot access gated repo" not in message
    assert "token in PyScribe's settings (Speaker separation)" in message
    assert "on the worker computer" in message
    assert "hf auth login" not in message
    assert "uv run" not in message
    assert raised.value.__cause__ is error


def test_diarizer_explains_how_to_get_access_when_the_model_is_withheld(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _pipeline_loading(monkeypatch, None)

    with pytest.raises(diarize.DiarizationUnavailableError, match="Accept the model's terms"):
        diarize.PyannoteDiarizer(ComputeDevice.CPU)
