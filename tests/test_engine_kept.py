import weakref

from engine_pipeline_helpers import FakeDiarizer, FakeRecognizer, keep_nothing

from pyscribe.domain.transcript import Transcript
from pyscribe.domain.transcription import ComputeDevice, ModelPreset, TranscriptionOptions, preset
from pyscribe.engine import runtime
from pyscribe.engine.api import EngineRequest, Keep, Report
from pyscribe.engine.hardware import Processor
from pyscribe.engine.pipeline import (
    Diarizer,
    DiarizerFactory,
    KeptModels,
    Recognizer,
    RecognizerFactory,
)
from pyscribe.engine.runtime import Gpu

GERMAN, ENGLISH = preset("german-turbo"), preset("english-distil")
CPU, CUDA = Processor.CPU, Processor.CUDA


def _ignore(stage: str, fraction: float, stage_fraction: float | None = None, /) -> None:
    del stage, fraction, stage_fraction


class _Loading:
    def __init__(self) -> None:
        self.loaded: list[tuple[str, Processor]] = []
        self.kept_while_loading: list[bool] = []
        self._last: weakref.ref[object] | None = None

    def _made[T](self, made: T, name: str, device: Processor) -> T:
        self.kept_while_loading.append(self._last is not None and self._last() is not None)
        self._last = weakref.ref(made)
        self.loaded.append((name, device))
        return made

    def recognizer(self, model: ModelPreset, device: Processor, report: Report) -> Recognizer:
        del report
        return self._made(FakeRecognizer([]), model.id, device)

    def diarizer(self, device: Processor, report: Report) -> Diarizer:
        del report
        return self._made(FakeDiarizer(), "speakers", device)


def test_a_model_the_last_job_loaded_is_used_again() -> None:
    loading = _Loading()
    kept = KeptModels(loading.recognizer, loading.diarizer)

    words = kept.recognizer(GERMAN, CUDA, _ignore)
    speakers = kept.diarizer(CUDA, _ignore)

    assert kept.recognizer(GERMAN, CUDA, _ignore) is words
    assert kept.diarizer(CUDA, _ignore) is speakers
    assert loading.loaded == [("german-turbo", CUDA), ("speakers", CUDA)]


def test_another_model_or_device_replaces_the_one_kept_once_that_is_gone() -> None:
    loading = _Loading()
    kept = KeptModels(loading.recognizer, loading.diarizer)

    kept.recognizer(GERMAN, CUDA, _ignore)
    kept.recognizer(ENGLISH, CUDA, _ignore)
    kept.recognizer(ENGLISH, CPU, _ignore)

    assert loading.loaded == [
        ("german-turbo", CUDA),
        ("english-distil", CUDA),
        ("english-distil", CPU),
    ]
    assert loading.kept_while_loading == [False, False, False]


def test_speakers_on_another_device_replace_the_speaker_model_kept() -> None:
    loading = _Loading()
    kept = KeptModels(loading.recognizer, loading.diarizer)

    kept.diarizer(CUDA, _ignore)
    kept.diarizer(CPU, _ignore)

    assert loading.loaded == [("speakers", CUDA), ("speakers", CPU)]
    assert loading.kept_while_loading == [False, False]


def test_the_engine_keeps_its_models_from_one_job_to_the_next() -> None:
    loaders: list[tuple[RecognizerFactory, DiarizerFactory]] = []

    def transcribe(
        request: EngineRequest,
        report: Report,
        load_recognizer: RecognizerFactory,
        load_diarizer: DiarizerFactory,
        keep: Keep,
    ) -> Transcript:
        del report, keep
        loaders.append((load_recognizer, load_diarizer))
        return Transcript(utterances=(), model=request.options.model, language="de")

    options = TranscriptionOptions(device=ComputeDevice.CPU)
    request = EngineRequest(tracks=("a.flac",), options=options)
    for _ in range(2):
        runtime.run(request, _ignore, keep_nothing, transcribe=transcribe, gpu=Gpu())

    assert loaders == [(runtime.KEPT.recognizer, runtime.KEPT.diarizer)] * 2
