"""Offline, a model that is not on this computer fails with one message that says what to do."""

import dataclasses
from collections.abc import Callable
from errno import ENOSPC
from functools import partial
from pathlib import Path
from typing import NoReturn

import pytest
from download_fakes import FakeDownloads, LoadedPipeline, Reported, fake_hub, recorder
from fake_engine_libs import (
    FakeAsr,
    FakeOnnxAsr,
    fake_whisper_libs,
)
from hang_guards import guarded
from huggingface_hub.errors import LocalEntryNotFoundError

from pyscribe.domain.errors import describe
from pyscribe.domain.transcription import (
    DIARIZATION_FILES,
    DIARIZATION_REPO,
    ModelPreset,
    preset,
)
from pyscribe.engine import diarize, hub, parakeet, whisper
from pyscribe.engine.hardware import Processor


def _offline(repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /) -> None:
    del repo, files, on_progress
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
            recorder(Reported()),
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
            recorder(Reported()),
            load_pipeline=lambda _repo: LoadedPipeline(),
            fetch=partial(hub.fetch_speaker_model, _offline_hub(tmp_path)),
        )

    said = describe(raised.value)
    assert said.startswith(f"The speaker model ({DIARIZATION_REPO}) is not on this computer yet")
    assert "terms" not in said
    assert "token" not in said


def test_a_hub_that_cannot_be_reached_without_a_reason_is_named_as_it_says(
    tmp_path: Path,
) -> None:
    def disabled(
        repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /
    ) -> None:
        del repo, files, on_progress
        msg = "Cannot find an appropriate cached snapshot folder\nand outgoing traffic is off."
        raise LocalEntryNotFoundError(msg)

    no_traffic = hub.HuggingFace(
        cached=lambda _r, _n: False, models_root=tmp_path, download=disabled
    )

    with pytest.raises(
        hub.ModelOfflineError, match=r"\(Cannot find an appropriate cached snapshot folder\)"
    ):
        hub.fetch_speaker_model(no_traffic, recorder(Reported()))


def _missing(*_: object, **__: object) -> NoReturn:
    msg = "Cannot find an appropriate cached snapshot folder and outgoing traffic is off."
    raise LocalEntryNotFoundError(msg)


def test_a_model_only_partly_on_this_computer_says_so_when_the_rest_cannot_be_fetched(
    tmp_path: Path,
) -> None:
    def what_the_hub_has(
        repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /
    ) -> None:
        del repo, files, on_progress  # offline, the hub hands back the partial snapshot it has

    partial_hub = hub.HuggingFace(
        cached=lambda _r, _n: False, models_root=tmp_path, download=what_the_hub_has
    )

    with pytest.raises(hub.ModelOfflineError) as raised:
        hub.fetch_speaker_model(partial_hub, recorder(Reported()))

    said = describe(raised.value)
    assert said.startswith(
        f"The speaker model ({DIARIZATION_REPO}) is only partly on this computer"
    )
    assert "Connect to the internet" in said


@pytest.mark.parametrize("missing", ["vocab.json", "preprocessor_config.json", "model.safetensors"])
def test_a_model_that_lacks_a_file_offline_is_not_converted_from_what_there_is(
    tmp_path: Path, missing: str
) -> None:
    turbo = preset("german-turbo")
    lacking = hub.HuggingFace(
        cached=lambda _r, name: name != missing,
        models_root=tmp_path,
        download=lambda _r, _f, _p: None,
    )
    converted: list[tuple[ModelPreset, object]] = []
    libs = dataclasses.replace(
        fake_whisper_libs(converted, []), fetch=partial(hub.fetch_model, lacking)
    )

    with pytest.raises(hub.ModelOfflineError) as raised:
        whisper.WhisperRecognizer(turbo, Processor.CPU, recorder(Reported()), libs=libs)

    assert describe(raised.value).startswith(
        f"The speech model {turbo.label} is only partly on this computer"
    )
    assert converted == []


def test_a_part_parakeet_fetches_itself_while_offline_is_explained_as_well(
    tmp_path: Path,
) -> None:
    english = preset("parakeet-cpu")

    with pytest.raises(hub.ModelOfflineError) as raised:
        parakeet.ParakeetRecognizer(
            english,
            Processor.CPU,
            recorder(Reported()),
            load=_missing,
            fetch=partial(hub.fetch_model, fake_hub(FakeDownloads(), (), tmp_path)),
        )

    assert describe(raised.value).startswith(f"The speech model {english.label} is not on")


def test_a_part_whisper_fetches_itself_while_offline_is_explained_as_well() -> None:
    large = preset("multilingual-large-v3")
    libs = fake_whisper_libs([], [], model=_missing)

    with pytest.raises(hub.ModelOfflineError) as raised:
        whisper.WhisperRecognizer(large, Processor.CPU, recorder(Reported()), libs=libs)

    assert describe(raised.value).startswith(f"The speech model {large.label} is not on")


@pytest.mark.parametrize("raised_as", [OSError, ValueError])
def test_a_model_that_cannot_be_converted_offline_says_to_connect_once(
    raised_as: type[Exception],
) -> None:
    turbo = preset("german-turbo")

    def convert(repo: str, out: Path) -> None:
        del repo, out
        try:
            _missing()
        except LocalEntryNotFoundError as error:
            msg = "We couldn't connect to 'https://huggingface.co' to load the files."
            raise raised_as(msg) from error

    libs = fake_whisper_libs([], [], convert=convert)

    with pytest.raises(hub.ModelOfflineError) as raised:
        whisper.WhisperRecognizer(turbo, Processor.CPU, recorder(Reported()), libs=libs)

    said = describe(raised.value)
    assert said.startswith(f"The speech model {turbo.label} is not on this computer yet")
    assert "(Cannot find an appropriate cached snapshot folder" in said
    assert "Connect to the internet" in said


def test_an_error_that_has_nothing_to_do_with_the_hub_stays_as_it_is() -> None:
    def convert(repo: str, out: Path) -> None:
        del repo, out
        raise OSError(ENOSPC, "No space left on device") from ValueError("while writing")

    libs = fake_whisper_libs([], [], convert=convert)

    with pytest.raises(OSError, match="No space left on device") as raised:
        whisper.WhisperRecognizer(
            preset("german-turbo"), Processor.CPU, recorder(Reported()), libs=libs
        )

    assert raised.value.errno == ENOSPC


def test_an_error_that_is_its_own_cause_stays_as_it_is() -> None:
    def convert(repo: str, out: Path) -> None:
        del repo, out
        full = OSError(ENOSPC, "No space left on device")
        raise full from full

    libs = fake_whisper_libs([], [], convert=convert)

    def load() -> None:
        whisper.WhisperRecognizer(
            preset("german-turbo"), Processor.CPU, recorder(Reported()), libs=libs
        )

    with pytest.raises(OSError, match="No space left on device"):
        guarded(load, raising=OSError)


def test_a_part_pyannote_fetches_itself_while_offline_is_explained_as_well(
    tmp_path: Path,
) -> None:
    on_disk = [(DIARIZATION_REPO, name) for name in DIARIZATION_FILES]

    with pytest.raises(hub.ModelOfflineError) as raised:
        diarize.PyannoteDiarizer(
            Processor.CPU,
            recorder(Reported()),
            load_pipeline=_missing,
            fetch=partial(hub.fetch_speaker_model, fake_hub(FakeDownloads(), on_disk, tmp_path)),
        )

    said = describe(raised.value)
    assert said.startswith(f"The speaker model ({DIARIZATION_REPO}) is not on")
    assert "terms" not in said
