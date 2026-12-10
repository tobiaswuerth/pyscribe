import json
from pathlib import Path

import pytest

from pyscribe.domain.transcription import ComputeDevice
from pyscribe.storage.settings import SettingsStore


def _device(store: SettingsStore) -> ComputeDevice:
    return store.load().transcription.options.device


def test_a_computer_without_stored_settings_gets_the_device_the_caller_chose(
    tmp_path: Path,
) -> None:
    store = SettingsStore(tmp_path / "settings.json", default_device=ComputeDevice.CPU)

    assert _device(store) is ComputeDevice.CPU


def test_without_a_chosen_default_the_model_default_applies(tmp_path: Path) -> None:
    assert _device(SettingsStore(tmp_path / "settings.json")) is ComputeDevice.CUDA


@pytest.mark.parametrize("stored", [ComputeDevice.CUDA, ComputeDevice.CPU])
def test_a_stored_device_is_never_changed(tmp_path: Path, stored: ComputeDevice) -> None:
    path = tmp_path / "settings.json"
    first = SettingsStore(path, default_device=stored)
    settings = first.load()
    first.save(settings)
    other = ComputeDevice.CPU if stored is ComputeDevice.CUDA else ComputeDevice.CUDA

    assert _device(SettingsStore(path, default_device=other)) is stored


def test_a_settings_file_that_never_chose_a_device_gets_the_default_but_keeps_the_rest(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"summary_model": "sonnet", "transcription": {"options": {"language": "de"}}}),
        encoding="utf-8",
    )

    settings = SettingsStore(path, default_device=ComputeDevice.CPU).load()

    assert settings.transcription.options.device is ComputeDevice.CPU
    assert settings.summary_model == "sonnet"
    assert settings.transcription.options.language == "de"


def test_a_file_with_other_transcription_settings_but_no_options_gets_the_default(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"transcription": {"backend": "remote"}}), encoding="utf-8")

    settings = SettingsStore(path, default_device=ComputeDevice.CPU).load()

    assert settings.transcription.backend == "remote"
    assert settings.transcription.options.device is ComputeDevice.CPU


def test_a_device_of_a_newer_version_gives_way_to_the_default_of_this_computer(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    options = {"model": "german-turbo", "language": "de", "device": "mps", "diarize": False}
    path.write_text(json.dumps({"transcription": {"options": options}}), encoding="utf-8")

    settings = SettingsStore(path, default_device=ComputeDevice.CPU).load()

    assert settings.transcription.options.device is ComputeDevice.CPU
    assert settings.transcription.options.diarize is False


def test_a_device_that_is_no_text_gives_way_to_the_default_of_this_computer(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"transcription": {"options": {"device": ["cuda"]}}}), "utf-8")

    settings = SettingsStore(path, default_device=ComputeDevice.CPU).load()

    assert settings.transcription.options.device is ComputeDevice.CPU
