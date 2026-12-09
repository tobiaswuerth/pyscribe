"""The controller's settings: what is saved, chosen and refused."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import MIC, WORKER, running_controller
from fakes import (
    FakeClock,
)

from pyscribe.domain.transcription import ComputeDevice, preset
from pyscribe.jobs.runners import LocalRunner
from pyscribe.storage.settings import SettingsStore
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.transcription import presets_for, runner_for


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_device_and_model_settings_are_saved(controller: AppController, tmp_path: Path) -> None:
    controller.transcription.set_device(ComputeDevice.CPU)
    controller.transcription.set_model("parakeet-cpu")
    controller.transcription.set_diarize(enabled=False)

    saved = SettingsStore(tmp_path / "settings.json").load().transcription
    assert saved.backend == "local"
    assert saved.options.device is ComputeDevice.CPU
    assert (saved.options.model, saved.options.diarize) == ("parakeet-cpu", False)
    assert isinstance(
        runner_for(controller.settings.transcription, controller._s.local_runner), LocalRunner
    )


@pytest.mark.parametrize("device", list(ComputeDevice))
def test_where_and_device_are_chosen_independently(
    controller: AppController, device: ComputeDevice
) -> None:
    controller.transcription.set_device(device)
    controller.transcription.set_remote(WORKER, "")
    assert (
        controller.settings.transcription.backend,
        controller.settings.transcription.options.device,
    ) == (
        "remote",
        device,
    )

    other = next(d for d in ComputeDevice if d is not device)
    controller.transcription.set_device(other)  # the worker gets this device with the job
    assert (
        controller.settings.transcription.backend,
        controller.settings.transcription.options.device,
    ) == (
        "remote",
        other,
    )

    controller.transcription.set_backend("local")
    assert controller.settings.transcription.options.device is other


def test_switching_language_picks_a_model_for_it(controller: AppController) -> None:
    controller.transcription.set_language("en")

    options = controller.settings.transcription.options
    assert options.language == "en"
    assert "en" in preset(options.model).languages
    assert presets_for(controller.settings.transcription.options.language)
    assert all(
        "en" in p.languages for p in presets_for(controller.settings.transcription.options.language)
    )

    controller.transcription.set_model("multilingual-large-v3")
    controller.transcription.set_language("de")
    options = controller.settings.transcription.options
    assert options.model == "multilingual-large-v3"  # it speaks both


def test_every_setting_survives_a_restart(controller: AppController, tmp_path: Path) -> None:
    (tmp_path / "Aufnahmen").mkdir()
    controller.folder.change(tmp_path / "Aufnahmen")
    controller.transcription.set_language("en")
    controller.transcription.set_model("multilingual-large-v3")
    controller.transcription.set_diarize(enabled=False)
    controller.transcription.set_auto_transcribe(enabled=False)
    controller.transcription.set_device(ComputeDevice.CPU)
    controller.transcription.set_remote(WORKER, "fixture-token")
    controller.devices.toggle(MIC.id)

    # A new session reads the same settings file.
    restarted = AppController(controller._s, controller._s.settings_store.load())

    assert restarted.settings == controller.settings
    assert restarted.folder.path == (tmp_path / "Aufnahmen").resolve()
    assert restarted.devices.selected == {"gone"}
    assert restarted.settings.transcription.backend == "remote"
    assert restarted.settings.transcription.options.device is ComputeDevice.CPU
    options = restarted.settings.transcription.options
    assert (options.language, options.model, options.diarize) == (
        "en",
        "multilingual-large-v3",
        False,
    )
    assert not restarted.settings.transcription.auto_transcribe
    assert restarted.settings.transcription.remote_url == WORKER
