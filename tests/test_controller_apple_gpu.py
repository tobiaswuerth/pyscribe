import logging
import threading
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import override

import pytest
from controller_harness import fakes_of, rebuilt, recorded_run, running_controller
from fake_core import ScriptedJob, ScriptedRunner
from fake_services import SwitchSettingsStore
from fakes import FakeClock, at_line
from hang_guards import WAIT_S, joined, threads_end, wait_released, wait_until

from pyscribe.domain.transcript import Transcript
from pyscribe.engine.api import Done
from pyscribe.engine.process import EngineHost
from pyscribe.jobs.runners import GpuSwitch, Runner
from pyscribe.storage.settings import Settings, SettingsStore
from pyscribe.ui.control.controller import AppController

DONE = Done(Transcript(utterances=(), model="german-turbo", language="de"))


class _Runners:
    def __init__(self) -> None:
        self.switches: list[GpuSwitch | None] = []
        self.engines: list[EngineHost] = []

    def __call__(self, engine: EngineHost, *, gpu: GpuSwitch | None = None) -> Runner:
        self.engines.append(engine)
        self.switches.append(gpu)
        return ScriptedRunner(ScriptedJob([DONE]))


def _controller(base: AppController, runners: _Runners, *, apple_silicon: bool) -> AppController:
    return rebuilt(replace(base._s, local_runner=runners, apple_silicon=apple_silicon))


@pytest.fixture
def base(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def _transcribed_switch(controller: AppController, runners: _Runners) -> GpuSwitch | None:
    controller.actions.transcribe(recorded_run(controller))  # queued: its runner is chosen
    [switch] = runners.switches
    return switch


def test_on_a_mac_a_transcription_tries_its_gpu_first_while_the_setting_is_on(
    base: AppController,
) -> None:
    runners = _Runners()
    controller = _controller(base, runners, apple_silicon=True)

    switch = _transcribed_switch(controller, runners)

    assert runners.engines == [controller._s.engine]
    assert switch is not None
    assert switch.on()
    assert controller.transcription.offers_apple_gpu


def test_elsewhere_a_transcription_has_no_apple_gpu_to_try(base: AppController) -> None:
    runners = _Runners()
    controller = _controller(base, runners, apple_silicon=False)

    assert _transcribed_switch(controller, runners) is None
    assert not controller.transcription.offers_apple_gpu


def test_a_gpu_that_failed_is_turned_off_and_the_reason_kept_until_it_is_turned_on(
    base: AppController, tmp_path: Path
) -> None:
    runners = _Runners()
    controller = _controller(base, runners, apple_silicon=True)
    switch = _transcribed_switch(controller, runners)
    assert switch is not None

    switch.failed("RuntimeError: Metal ran out of memory")

    saved = SettingsStore(tmp_path / "settings.json").load().transcription
    assert (saved.apple_gpu, saved.apple_gpu_off_because) == (
        False,
        "RuntimeError: Metal ran out of memory",
    )
    assert not switch.on()
    controller.transcription.set_apple_gpu(enabled=True)
    assert (controller.settings.transcription.apple_gpu, switch.on()) == (True, True)
    assert controller.settings.transcription.apple_gpu_off_because == ""


class _HeldSave(SwitchSettingsStore):
    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.hold_next = False
        self.holding = threading.Event()
        self.release = threading.Event()

    @override
    def save(self, settings: Settings) -> None:
        if self.hold_next:
            self.hold_next = False
            self.holding.set()
            wait_released(self.release, "the test never let the held save finish")
        super().save(settings)


def _waits_for_the_settings(thread: threading.Thread) -> bool:
    return any(
        at_line(thread, f"SettingsKeeper.{step}", "with self._lock") for step in ("edit", "update")
    )


def test_a_gpu_failure_is_kept_while_the_window_changes_settings_at_the_same_time(
    base: AppController, tmp_path: Path
) -> None:
    runners, store = _Runners(), _HeldSave(tmp_path / "settings.json")
    controller = rebuilt(
        replace(base._s, local_runner=runners, apple_silicon=True, settings_store=store)
    )
    switch = _transcribed_switch(controller, runners)
    assert switch is not None
    chosen = next(
        model
        for model in ("german-turbo", "multilingual-large-v3")
        if model != controller.settings.transcription.options.model
    )
    store.hold_next = True

    with threads_end():
        chooser = threading.Thread(target=controller.transcription.set_model, args=(chosen,))
        chooser.start()
        assert store.holding.wait(WAIT_S)
        failing = threading.Thread(target=switch.failed, args=("RuntimeError: Metal ran out",))
        failing.start()
        wait_until(lambda: _waits_for_the_settings(failing), what="the failure to wait its turn")
        store.release.set()
        joined(chooser)
        joined(failing)

    transcription = controller.settings.transcription
    assert (transcription.options.model, transcription.apple_gpu) == (chosen, False)


def test_a_gpu_failure_that_cannot_be_saved_is_logged_and_the_transcript_kept(
    base: AppController, caplog: pytest.LogCaptureFixture
) -> None:
    runners = _Runners()
    controller = _controller(base, runners, apple_silicon=True)
    switch = _transcribed_switch(controller, runners)
    assert switch is not None
    fakes_of(controller).settings_store.save_error = PermissionError("settings.json is read-only")

    with caplog.at_level(logging.WARNING):
        switch.failed("RuntimeError: Metal ran out of memory")

    assert "Could not turn the Apple GPU off" in caplog.text
    assert "settings.json is read-only" in caplog.text


def test_settings_of_an_earlier_version_use_the_apple_gpu(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('{"version": 1, "transcription": {"backend": "local"}}', encoding="utf-8")

    transcription = SettingsStore(path).load().transcription

    assert (transcription.apple_gpu, transcription.apple_gpu_off_because) == (True, "")


def test_a_reason_no_file_can_hold_is_kept_with_its_bad_characters_replaced(
    base: AppController, tmp_path: Path
) -> None:
    runners = _Runners()
    controller = _controller(base, runners, apple_silicon=True)
    switch = _transcribed_switch(controller, runners)
    assert switch is not None

    switch.failed("cannot open /models/model-\udce9.bin")  # a path with a byte no codec reads

    saved = SettingsStore(tmp_path / "settings.json").load().transcription
    assert (saved.apple_gpu, saved.apple_gpu_off_because) == (
        False,
        "cannot open /models/model-?.bin",
    )
