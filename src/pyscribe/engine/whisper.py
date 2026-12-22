from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol

import ctranslate2
from faster_whisper import BatchedInferencePipeline, WhisperModel
from transformers import WhisperFeatureExtractor, WhisperTokenizer

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import ModelPreset
from pyscribe.engine.api import Report
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio
from pyscribe.engine.cuda_libs import load_cublas
from pyscribe.engine.hardware import Processor
from pyscribe.engine.hub import HuggingFace, fetch_model, offline_explained, speech_model_name
from pyscribe.engine.models import Converter, ensure_converted

_BATCH = {Processor.CUDA: 16, Processor.CPU: 4, Processor.APPLE_GPU: 8}
_COMPUTE_TYPE = {Processor.CUDA: "float16", Processor.CPU: "int8", Processor.APPLE_GPU: "float16"}


class _Word(Protocol):
    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...

    @property
    def word(self) -> str: ...


class _Segment(Protocol):
    @property
    def end(self) -> float: ...

    @property
    def words(self) -> Iterable[_Word] | None: ...


class _DeviceModel(Protocol):
    @property
    def model_is_loaded(self) -> bool: ...

    def load_model(self) -> None: ...

    def unload_model(self, *, to_cpu: bool) -> None: ...


class _LoadedModel(Protocol):
    @property
    def model(self) -> _DeviceModel: ...


class _Pipeline(Protocol):
    @property
    def model(self) -> _LoadedModel: ...

    def transcribe(
        self, audio: Audio, *, language: str, batch_size: int, word_timestamps: bool
    ) -> tuple[Iterable[_Segment], object]: ...


class ModelFactory[M](Protocol):
    def __call__(self, path: str, /, *, device: str, compute_type: str) -> M: ...


class PipelineFactory[M](Protocol):
    def __call__(self, model: M, /) -> _Pipeline: ...


class _PipelineLoader(Protocol):
    def __call__(self, path: str, /, *, device: str, compute_type: str) -> _Pipeline: ...


def pipeline_loader[M](model: ModelFactory[M], pipeline: PipelineFactory[M]) -> _PipelineLoader:
    def load(path: str, /, *, device: str, compute_type: str) -> _Pipeline:
        return pipeline(model(path, device=device, compute_type=compute_type))

    return load


@dataclass(frozen=True, slots=True)
class WhisperLibs:
    load: _PipelineLoader
    ensure_converted: Callable[[ModelPreset, Converter], str]
    load_cublas: Callable[[], None]
    fetch: Callable[[ModelPreset, Report], None]
    convert: Converter


def _converting(report: Report, convert: Converter, repo: str, out: Path) -> None:
    report("Converting speech model", 0.0)
    convert(repo, out)


class WhisperRecognizer:
    def __init__(
        self,
        preset: ModelPreset,
        device: Processor,
        report: Report,
        *,
        libs: WhisperLibs | None = None,
    ) -> None:
        libs = libs or _REAL_LIBS
        libs.fetch(preset, report)
        with offline_explained(speech_model_name(preset)):
            path = libs.ensure_converted(preset, partial(_converting, report, libs.convert))
        if device is Processor.CUDA:
            libs.load_cublas()
        self._device = device
        with offline_explained(speech_model_name(preset)):
            self._pipeline = libs.load(
                path, device=device.value, compute_type=_COMPUTE_TYPE[device]
            )

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        with self._on_the_gpu():
            return self._words(audio, language, on_progress)

    def _words(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        duration = len(audio) / SAMPLE_RATE
        if duration == 0:
            return []
        words: list[Word] = []
        segments, _ = self._pipeline.transcribe(
            audio, language=language, batch_size=_BATCH[self._device], word_timestamps=True
        )
        for segment in segments:
            words.extend(
                Word(start=float(w.start), end=float(w.end), text=w.word)
                for w in segment.words or []
            )
            on_progress(min(float(segment.end) / duration, 1.0))
        return words

    @contextmanager
    def _on_the_gpu(self) -> Iterator[None]:
        if self._device is not Processor.CUDA:
            yield
            return
        model = self._pipeline.model.model
        if not model.model_is_loaded:
            model.load_model()
        try:
            yield
        finally:
            model.unload_model(to_cpu=True)  # in memory for the next job, which then skips the disk


class _Converter(Protocol):
    def convert(self, output_dir: str, /, *, quantization: str, force: bool) -> object: ...


class _ConverterFactory(Protocol):
    def __call__(self, repo: str, /, *, load_as_float16: bool) -> _Converter: ...


class _SavesTo(Protocol):
    def save_pretrained(self, save_directory: str, /) -> object: ...


class _WritesJson(Protocol):
    def to_json_file(self, json_file_path: str, /) -> object: ...


def convert_whisper(
    repo: str,
    out: Path,
    *,
    converter: _ConverterFactory = ctranslate2.converters.TransformersConverter,
    tokenizer: Callable[[str], _SavesTo] = WhisperTokenizer.from_pretrained,
    extractor: Callable[[str], _WritesJson] = WhisperFeatureExtractor.from_pretrained,
) -> None:
    # Also writes the tokenizer.json and preprocessor_config.json faster-whisper reads; large-v3
    # models need the 128 mel bins recorded there.
    converter(repo, load_as_float16=True).convert(str(out), quantization="float16", force=True)
    tokenizer(repo).save_pretrained(str(out))
    extractor(repo).to_json_file(str(out / "preprocessor_config.json"))


_REAL_LIBS = WhisperLibs(
    load=pipeline_loader(WhisperModel, BatchedInferencePipeline),
    ensure_converted=ensure_converted,
    load_cublas=load_cublas,
    fetch=partial(fetch_model, HuggingFace()),
    convert=convert_whisper,
)
