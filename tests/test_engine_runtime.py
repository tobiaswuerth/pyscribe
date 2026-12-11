from collections.abc import Callable, Sequence

import pytest
from engine_pipeline_helpers import keep_nothing

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcript import Transcript, Word
from pyscribe.domain.transcription import (
    ComputeDevice,
    TranscriptionOptions,
    preset,
)
from pyscribe.engine import runtime
from pyscribe.engine.api import EngineRequest
from pyscribe.engine.audio_io import Audio
from pyscribe.engine.diarize import PyannoteDiarizer
from pyscribe.engine.hardware import Processor
from pyscribe.engine.runtime import Gpu


def _never_transcribe(*args: object) -> Transcript:
    del args
    msg = "a model was loaded"
    raise AssertionError(msg)


def _ignore_progress(stage: str, fraction: float, stage_fraction: float | None = None, /) -> None:
    del stage, fraction, stage_fraction


def _no_gpu(*, platform: str, cuda_build: bool) -> Gpu:
    return Gpu(available=lambda: False, built_with_cuda=lambda: cuda_build, platform=platform)


def _request(model: str = "german-turbo", *, diarize: bool = True) -> EngineRequest:
    options = TranscriptionOptions(model=model, device=ComputeDevice.CUDA, diarize=diarize)
    return EngineRequest(tracks=("never-read.flac",), options=options)


@pytest.mark.parametrize(
    ("platform", "cuda_build", "expected"),
    [
        ("linux", True, r"No CUDA GPU on this computer; choose Processor \(CPU\)"),
        (
            "win32",
            False,
            r"installed without CUDA support.*--torch-backend auto.*Processor \(CPU\)",
        ),
        ("darwin", False, r"A Mac has no CUDA GPU; choose Processor \(CPU\)"),
    ],
    ids=["no gpu", "cpu build of pytorch", "mac"],
)
def test_choosing_the_gpu_without_one_fails_before_loading_models_and_names_the_cause(
    platform: str, *, cuda_build: bool, expected: str
) -> None:
    gpu = _no_gpu(platform=platform, cuda_build=cuda_build)

    with pytest.raises(UserError, match=expected):
        runtime.run(
            _request(), _ignore_progress, keep_nothing, transcribe=_never_transcribe, gpu=gpu
        )


@pytest.mark.parametrize(
    ("model", "diarize", "refused"),
    [
        ("german-turbo", False, True),
        ("parakeet-cpu", True, True),
        ("parakeet-cpu", False, False),  # nothing does: Parakeet always runs on the CPU
    ],
)
def test_the_gpu_is_demanded_only_when_a_part_of_the_job_uses_it(
    model: str, *, diarize: bool, refused: bool
) -> None:
    gpu = _no_gpu(platform="linux", cuda_build=True)
    transcript = Transcript(utterances=(), model=model, language="de")

    def transcribe(*_args: object) -> Transcript:
        return transcript

    request = _request(model, diarize=diarize)
    if refused:
        with pytest.raises(UserError):
            runtime.run(request, _ignore_progress, keep_nothing, transcribe=transcribe, gpu=gpu)
    else:
        result = runtime.run(
            request, _ignore_progress, keep_nothing, transcribe=transcribe, gpu=gpu
        )
        assert result is transcript


class _Marker:
    def __init__(self, *args: object) -> None:
        self.args = args

    def transcribe(
        self, audio: Audio, language: str, on_progress: Callable[[float], None]
    ) -> list[Word]:
        raise NotImplementedError


class Whisper(_Marker):
    pass


class Parakeet(_Marker):
    pass


@pytest.mark.parametrize(
    ("model", "adapter"), [("german-turbo", "Whisper"), ("parakeet-cpu", "Parakeet")]
)
def test_each_model_is_loaded_by_its_own_adapter(model: str, adapter: str) -> None:
    recognizer = runtime.load_recognizer(
        preset(model),
        Processor.CPU,
        _ignore_progress,
        whisper=Whisper,
        parakeet=Parakeet,
    )

    assert type(recognizer).__name__ == adapter
    assert isinstance(recognizer, _Marker)
    assert recognizer.args == (preset(model), Processor.CPU, _ignore_progress)


@pytest.mark.parametrize(
    ("device", "cuda_available"),
    [(ComputeDevice.CPU, False), (ComputeDevice.CUDA, True)],
)
def test_run_transcribes_with_the_real_adapters_when_the_device_is_usable(
    device: ComputeDevice, *, cuda_available: bool
) -> None:
    transcript = Transcript(utterances=(), model="german-turbo", language="de")
    calls: list[tuple[object, ...]] = []

    def fake_transcribe(*args: object) -> Transcript:
        calls.append(args)
        return transcript

    gpu = Gpu(available=lambda: cuda_available)
    request = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions(device=device))

    def keep(words: Sequence[Word]) -> None:
        del words

    result = runtime.run(request, _ignore_progress, keep, transcribe=fake_transcribe, gpu=gpu)

    assert result is transcript
    assert calls == [(request, _ignore_progress, runtime.load_recognizer, PyannoteDiarizer, keep)]


def test_an_apple_gpu_that_cannot_be_used_fails_before_any_model_loads() -> None:
    options = TranscriptionOptions(device=ComputeDevice.CPU)
    request = EngineRequest(tracks=("never-read.flac",), options=options, apple_gpu=True)
    gpu = Gpu(mps_available=lambda: False)

    with pytest.raises(UserError, match="This Mac's GPU cannot be used"):
        runtime.run(request, _ignore_progress, keep_nothing, transcribe=_never_transcribe, gpu=gpu)


def test_the_apple_gpu_is_not_asked_for_when_no_part_of_the_job_uses_it() -> None:
    transcript = Transcript(utterances=(), model="parakeet-cpu", language="de")
    options = TranscriptionOptions(model="parakeet-cpu", device=ComputeDevice.CPU, diarize=False)
    request = EngineRequest(tracks=("a.flac",), options=options, apple_gpu=True)
    gpu = Gpu(mps_available=lambda: False)

    result = runtime.run(
        request, _ignore_progress, keep_nothing, transcribe=lambda *_a: transcript, gpu=gpu
    )

    assert result is transcript


def test_a_usable_apple_gpu_transcribes() -> None:
    transcript = Transcript(utterances=(), model="german-turbo", language="de")
    options = TranscriptionOptions(device=ComputeDevice.CPU)
    request = EngineRequest(tracks=("a.flac",), options=options, apple_gpu=True)
    gpu = Gpu(mps_available=lambda: True)

    result = runtime.run(
        request, _ignore_progress, keep_nothing, transcribe=lambda *_a: transcript, gpu=gpu
    )

    assert result is transcript
