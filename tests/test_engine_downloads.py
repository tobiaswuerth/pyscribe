"""A model a job has to download first shows how far the download is."""

import dataclasses
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from fake_engine_libs import FakeAsr, FakeOnnxAsr, FakeWhisperPipeline, fake_whisper_libs
from huggingface_hub.errors import LocalEntryNotFoundError
from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

from pyscribe.domain.errors import describe
from pyscribe.domain.transcription import (
    DIARIZATION_FILE,
    DIARIZATION_REPO,
    DIARIZATION_WEIGHTS,
    PRESETS,
    ModelPreset,
    preset,
)
from pyscribe.engine import diarize, hub, parakeet, whisper
from pyscribe.engine.api import Report
from pyscribe.engine.hardware import Processor

Reported = list[tuple[str, float, float | None]]


def _recorder(reported: Reported) -> Report:
    def report(stage: str, fraction: float, stage_fraction: float | None = None, /) -> None:
        reported.append((stage, fraction, stage_fraction))

    return report


class FakeDownloads:
    """Records each download and reports it half and then fully done, as the Hub's bars would."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def __call__(self, repo: str, weights: str, on_progress: Callable[[float], None], /) -> None:
        self.asked.append((repo, weights))
        on_progress(0.5)
        on_progress(1.0)


def _hub(
    downloads: FakeDownloads, cached: Iterable[tuple[str, str]], root: Path
) -> hub.HuggingFace:
    files = set(cached)
    return hub.HuggingFace(
        cached=lambda repo, name: (repo, name) in files, models_root=root, download=downloads
    )


def test_a_speech_model_not_on_this_computer_is_downloaded_showing_how_far(
    tmp_path: Path,
) -> None:
    downloads, reported = FakeDownloads(), Reported()
    large = preset("multilingual-large-v3")

    hub.fetch_model(_hub(downloads, (), tmp_path), large, _recorder(reported))

    assert downloads.asked == [(large.source, "model.bin")]
    assert reported == [
        ("Downloading speech model", 0.0, 0.0),
        ("Downloading speech model", 0.0, 0.5),
        ("Downloading speech model", 0.0, 1.0),
    ]


def test_a_speech_model_on_this_computer_is_not_downloaded_again(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()
    parakeet_v3 = preset("parakeet-cpu")
    files = [(parakeet_v3.cache_repo, parakeet_v3.cache_file)]

    hub.fetch_model(_hub(downloads, files, tmp_path), parakeet_v3, _recorder(reported))

    assert (downloads.asked, reported) == ([], [])


def test_a_model_to_convert_downloads_its_weights_from_its_source(tmp_path: Path) -> None:
    downloads = FakeDownloads()
    german = preset("german-turbo")

    hub.fetch_model(_hub(downloads, (), tmp_path), german, _recorder(Reported()))

    assert downloads.asked == [(german.source, "*.safetensors")]


def test_each_preset_downloads_the_weights_its_library_loads() -> None:
    weights = {p.id: (p.cache_repo or p.source, p.weights) for p in PRESETS}

    assert weights == {
        "german-turbo": ("primeline/whisper-large-v3-turbo-german", "*.safetensors"),
        "swiss-german": ("matildecs/whisper-large-stt4sg", "*.safetensors"),
        "parakeet-cpu": ("istupakov/parakeet-tdt-0.6b-v3-onnx", "*.int8.onnx"),
        "english-distil": ("distil-whisper/distil-large-v3.5-ct2", "model.bin"),
        "english-parakeet": ("istupakov/parakeet-tdt-0.6b-v2-onnx", "*.int8.onnx"),
        "multilingual-large-v3": ("Systran/faster-whisper-large-v3", "model.bin"),
    }


def test_whisper_downloads_then_converts_a_model_it_has_not_got(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()
    created: list[FakeWhisperPipeline] = []
    converted: list[tuple[str, Path]] = []

    def convert(repo: str, out: Path) -> None:
        converted.append((repo, out))

    def ensure_converted(wanted: ModelPreset, converter: Callable[[str, Path], None]) -> str:
        converter(wanted.source, tmp_path / "converted")
        return str(tmp_path / "converted")

    libs = dataclasses.replace(
        fake_whisper_libs([], created),
        fetch=partial(hub.fetch_model, _hub(downloads, (), tmp_path)),
        convert=convert,
        ensure_converted=ensure_converted,
    )
    whisper.WhisperRecognizer(preset("german-turbo"), Processor.CPU, _recorder(reported), libs=libs)

    assert [stage for stage, _, _ in reported] == [
        "Downloading speech model",
        "Downloading speech model",
        "Downloading speech model",
        "Converting speech model",
    ]
    assert converted == [(preset("german-turbo").source, tmp_path / "converted")]


def test_parakeet_downloads_a_model_it_has_not_got_before_loading_it(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()
    fake = FakeOnnxAsr(FakeAsr([]))

    parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"),
        Processor.CPU,
        _recorder(reported),
        load=parakeet.asr_loader(fake.load_model, fake.load_vad),
        fetch=partial(hub.fetch_model, _hub(downloads, (), tmp_path)),
    )

    assert downloads.asked == [("istupakov/parakeet-tdt-0.6b-v3-onnx", "*.int8.onnx")]
    assert [stage for stage, _, _ in reported][-1] == "Loading speech model"


class _Loaded:
    def to(self, device: object) -> "_Loaded":
        del device
        return self

    def __call__(self, inputs: dict[str, object], hook: object) -> object:
        del inputs, hook
        return None


def test_the_speaker_model_is_downloaded_once_showing_how_far(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()

    for cached in ((), [(DIARIZATION_REPO, DIARIZATION_FILE)]):
        diarize.PyannoteDiarizer(
            Processor.CPU,
            _recorder(reported),
            load_pipeline=lambda _repo: _Loaded(),
            fetch=partial(hub.fetch_speaker_model, _hub(downloads, cached, tmp_path)),
        )

    assert downloads.asked == [(DIARIZATION_REPO, DIARIZATION_WEIGHTS)]
    assert reported[-1] == ("Downloading speaker model", 0.0, 1.0)


def test_a_speaker_model_the_hub_withholds_explains_how_to_get_access(tmp_path: Path) -> None:
    def refuse(repo: str, weights: str, on_progress: Callable[[float], None], /) -> None:
        del repo, weights, on_progress
        msg = "Cannot access gated repo"
        raise OSError(msg)

    withheld = hub.HuggingFace(cached=lambda _r, _n: False, models_root=tmp_path, download=refuse)

    with pytest.raises(diarize.DiarizationUnavailableError, match="Accept the model's terms"):
        diarize.PyannoteDiarizer(
            Processor.CPU,
            _recorder(Reported()),
            load_pipeline=lambda _repo: _Loaded(),
            fetch=partial(hub.fetch_speaker_model, withheld),
        )


def _offline(repo: str, weights: str, on_progress: Callable[[float], None], /) -> None:
    del repo, weights, on_progress
    reason = ConnectionError("[Errno 11001] getaddrinfo failed")
    msg = "An error happened while trying to locate the files on the Hub."
    raise LocalEntryNotFoundError(msg) from reason


def _offline_hub(root: Path) -> hub.HuggingFace:
    return hub.HuggingFace(cached=lambda _r, _n: False, models_root=root, download=_offline)


def test_a_speech_model_that_cannot_be_downloaded_offline_says_to_connect_once(
    tmp_path: Path,
) -> None:
    fake = FakeOnnxAsr(FakeAsr([]))
    english = preset("parakeet-cpu")

    with pytest.raises(hub.ModelOfflineError) as raised:
        parakeet.ParakeetRecognizer(
            english,
            Processor.CPU,
            _recorder(Reported()),
            load=parakeet.asr_loader(fake.load_model, fake.load_vad),
            fetch=partial(hub.fetch_model, _offline_hub(tmp_path)),
        )

    said = describe(raised.value)
    assert said.startswith(f"The speech model {english.label} is not on this computer yet")
    assert "Connect to the internet" in said
    assert "ConnectionError: [Errno 11001] getaddrinfo failed" in said


def test_a_speaker_model_that_cannot_be_downloaded_offline_says_so_and_not_the_terms(
    tmp_path: Path,
) -> None:
    with pytest.raises(hub.ModelOfflineError) as raised:
        diarize.PyannoteDiarizer(
            Processor.CPU,
            _recorder(Reported()),
            load_pipeline=lambda _repo: _Loaded(),
            fetch=partial(hub.fetch_speaker_model, _offline_hub(tmp_path)),
        )

    said = describe(raised.value)
    assert said.startswith(f"The speaker model ({DIARIZATION_REPO}) is not on this computer yet")
    assert "terms" not in said
    assert "token" not in said


def test_a_hub_that_cannot_be_reached_without_a_reason_is_named_as_it_says(
    tmp_path: Path,
) -> None:
    def disabled(repo: str, weights: str, on_progress: Callable[[float], None], /) -> None:
        del repo, weights, on_progress
        msg = "Cannot find an appropriate cached snapshot folder\nand outgoing traffic is off."
        raise LocalEntryNotFoundError(msg)

    no_traffic = hub.HuggingFace(
        cached=lambda _r, _n: False, models_root=tmp_path, download=disabled
    )

    with pytest.raises(
        hub.ModelOfflineError, match=r"\(Cannot find an appropriate cached snapshot folder\)"
    ):
        hub.fetch_speaker_model(no_traffic, _recorder(Reported()))


class FakeSnapshot:
    """Drives a progress class as snapshot_download does: a bar of files and bars of bytes."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.counted = 0.0

    def __call__(self, repo: str, **options: object) -> str:
        self.calls.append({"repo": repo, **options})
        bar_class = options["tqdm_class"]
        assert isinstance(bar_class, type)
        assert issubclass(bar_class, hub_tqdm)
        files = bar_class(total=2, desc="Fetching 2 files")
        written = bar_class(desc="Reconstructing", total=0, initial=0, unit="B", unit_scale=True)
        written.total = 400
        written.update(100)
        files.update(1)
        written.update(300)
        files.update(1)
        self.counted = written.n
        return f"/cache/{repo}"


def test_a_download_reports_the_bytes_written_of_all_its_files() -> None:
    snapshot, fractions = FakeSnapshot(), list[float]()

    hub.download_weights("org/model", "model.bin", fractions.append, snapshot=snapshot)

    assert fractions == [0.25, 1.0]
    assert snapshot.counted == 400
    (call,) = snapshot.calls
    assert (call["repo"], call["allow_patterns"]) == ("org/model", ["model.bin"])


def _bytes_of(updates: list[int], total: int) -> list[float]:
    fractions: list[float] = []

    def snapshot(repo: str, **options: object) -> str:
        bar_class = options["tqdm_class"]
        assert isinstance(bar_class, type)
        bar = bar_class(desc="Reconstructing", total=total, unit="B")
        for n in updates:
            bar.update(n)
        return repo

    hub.download_weights("org/model", "model.bin", fractions.append, snapshot=snapshot)
    return fractions


def test_bytes_past_the_total_report_the_download_done_once() -> None:
    assert _bytes_of([150, 10], total=100) == [1.0]


def test_a_bar_without_a_total_yet_reports_nothing() -> None:
    assert _bytes_of([5, 5], total=0) == []


def test_a_download_reports_only_steps_large_enough_to_show() -> None:
    fractions: list[float] = []

    def snapshot(repo: str, **options: object) -> str:
        bar_class = options["tqdm_class"]
        assert isinstance(bar_class, type)
        bar = bar_class(desc="Reconstructing", total=1000, unit="B")
        for _ in range(1000):
            bar.update(1)
        return repo

    hub.download_weights("org/model", "model.bin", fractions.append, snapshot=snapshot)

    assert len(fractions) == 100
    assert fractions[-1] == 1.0
    assert np.all(np.diff(fractions) > 0)
