"""A model a job has to download first shows how far the download is."""

import dataclasses
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from download_fakes import FakeDownloads, LoadedPipeline, Reported, fake_hub, recorder
from fake_engine_libs import (
    FakeAsr,
    FakeOnnxAsr,
    FakeWhisperPipeline,
    fake_whisper_libs,
)
from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

from pyscribe.domain.transcription import (
    DIARIZATION_FILES,
    DIARIZATION_REPO,
    PRESETS,
    ModelPreset,
    preset,
)
from pyscribe.engine import diarize, hub, parakeet, whisper
from pyscribe.engine.hardware import Processor


def test_a_speech_model_not_on_this_computer_is_downloaded_showing_how_far(
    tmp_path: Path,
) -> None:
    downloads, reported = FakeDownloads(), Reported()
    large = preset("multilingual-large-v3")

    hub.fetch_model(fake_hub(downloads, (), tmp_path), large, recorder(reported))

    assert downloads.asked == [(large.source, large.files)]
    assert reported == [
        ("Downloading speech model", 0.0, 0.0),
        ("Downloading speech model", 0.0, 0.5),
        ("Downloading speech model", 0.0, 1.0),
    ]


def test_a_speech_model_on_this_computer_is_not_downloaded_again(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()
    parakeet_v3 = preset("parakeet-cpu")
    on_disk = [(parakeet_v3.cache_repo, name) for name in parakeet_v3.files]

    hub.fetch_model(fake_hub(downloads, on_disk, tmp_path), parakeet_v3, recorder(reported))

    assert (downloads.asked, reported) == ([], [])


@pytest.mark.parametrize("missing", ["config.json", "encoder-model.int8.onnx", "vocab.txt"])
def test_a_speech_model_that_lacks_a_file_is_downloaded_again(tmp_path: Path, missing: str) -> None:
    downloads = FakeDownloads()
    parakeet_v3 = preset("parakeet-cpu")
    on_disk = [(parakeet_v3.cache_repo, name) for name in parakeet_v3.files if name != missing]

    hub.fetch_model(fake_hub(downloads, on_disk, tmp_path), parakeet_v3, recorder(Reported()))

    assert downloads.asked == [(parakeet_v3.cache_repo, parakeet_v3.files)]


def test_a_model_to_convert_downloads_all_its_conversion_reads_from_its_source(
    tmp_path: Path,
) -> None:
    downloads = FakeDownloads()
    german = preset("german-turbo")

    hub.fetch_model(fake_hub(downloads, (), tmp_path), german, recorder(Reported()))

    assert downloads.asked == [(german.source, german.files)]


def test_each_preset_downloads_the_weights_its_library_loads() -> None:
    big = (".safetensors", ".bin", ".onnx")
    weights = {
        p.id: (p.cache_repo or p.source, [name for name in p.files if name.endswith(big)])
        for p in PRESETS
    }

    int8 = ["decoder_joint-model.int8.onnx", "encoder-model.int8.onnx"]
    assert weights == {
        "german-turbo": ("primeline/whisper-large-v3-turbo-german", ["model.safetensors"]),
        "swiss-german": (
            "matildecs/whisper-large-stt4sg",
            ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"],
        ),
        "parakeet-cpu": ("istupakov/parakeet-tdt-0.6b-v3-onnx", int8),
        "english-distil": ("distil-whisper/distil-large-v3.5-ct2", ["model.bin"]),
        "english-parakeet": ("istupakov/parakeet-tdt-0.6b-v2-onnx", int8),
        "multilingual-large-v3": ("Systran/faster-whisper-large-v3", ["model.bin"]),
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
        fetch=partial(hub.fetch_model, fake_hub(downloads, (), tmp_path)),
        convert=convert,
        ensure_converted=ensure_converted,
    )
    whisper.WhisperRecognizer(preset("german-turbo"), Processor.CPU, recorder(reported), libs=libs)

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
        recorder(reported),
        load=parakeet.asr_loader(fake.load_model, fake.load_vad),
        fetch=partial(hub.fetch_model, fake_hub(downloads, (), tmp_path)),
    )

    assert [repo for repo, _ in downloads.asked] == ["istupakov/parakeet-tdt-0.6b-v3-onnx"]
    assert [stage for stage, _, _ in reported][-1] == "Loading speech model"


def test_the_speaker_model_is_downloaded_once_showing_how_far(tmp_path: Path) -> None:
    downloads, reported = FakeDownloads(), Reported()

    for cached in ((), [(DIARIZATION_REPO, name) for name in DIARIZATION_FILES]):
        diarize.PyannoteDiarizer(
            Processor.CPU,
            recorder(reported),
            load_pipeline=lambda _repo: LoadedPipeline(),
            fetch=partial(hub.fetch_speaker_model, fake_hub(downloads, cached, tmp_path)),
        )

    assert downloads.asked == [(DIARIZATION_REPO, DIARIZATION_FILES)]
    assert reported[-1] == ("Downloading speaker model", 0.0, 1.0)


def test_a_speaker_model_the_hub_withholds_explains_how_to_get_access(tmp_path: Path) -> None:
    def refuse(repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /) -> None:
        del repo, files, on_progress
        msg = "Cannot access gated repo"
        raise OSError(msg)

    withheld = hub.HuggingFace(cached=lambda _r, _n: False, models_root=tmp_path, download=refuse)

    with pytest.raises(diarize.DiarizationUnavailableError, match="Accept the model's terms"):
        diarize.PyannoteDiarizer(
            Processor.CPU,
            recorder(Reported()),
            load_pipeline=lambda _repo: LoadedPipeline(),
            fetch=partial(hub.fetch_speaker_model, withheld),
        )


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

    hub.download_files("org/model", ("model.bin",), fractions.append, snapshot=snapshot)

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

    hub.download_files("org/model", ("model.bin",), fractions.append, snapshot=snapshot)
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

    hub.download_files("org/model", ("model.bin",), fractions.append, snapshot=snapshot)

    assert len(fractions) == 100
    assert fractions[-1] == 1.0
    assert np.all(np.diff(fractions) > 0)


def test_the_bars_of_a_download_start_no_thread() -> None:
    started: list[set[threading.Thread]] = []

    def snapshot(repo: str, **options: object) -> str:
        bar_class = options["tqdm_class"]
        assert isinstance(bar_class, type)
        before = set(threading.enumerate())
        with bar_class(desc="Reconstructing", total=10, unit="B") as bar:
            bar.update(10)
            started.append(set(threading.enumerate()) - before)
        return repo

    hub.download_files("org/model", ("model.bin",), lambda _fraction: None, snapshot=snapshot)

    assert started == [set()]
