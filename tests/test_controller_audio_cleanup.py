from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from controller_harness import NOW, fakes_of, rebuilt, running_controller, transcribed_run
from fakes import FakeClock
from hang_guards import wait_until

from pyscribe.ui.control.cleanup import AudioCleanup
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def _week_later(controller: AppController) -> AppController:
    return rebuilt(replace(controller._s, now=lambda: NOW + timedelta(days=8)))


def _audio_deleted(controller: AppController, run_id: str) -> bool:
    return controller._s.store.load_info(run_id).audio_deleted


def test_at_the_start_the_rule_deletes_what_it_finds_due(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    store = controller._s.settings_store
    store.save(store.load().model_copy(update={"delete_audio_after": "7d"}))
    later = _week_later(controller)

    later.cleanup.start()
    try:
        wait_until(lambda: _audio_deleted(later, run_id))
    finally:
        later.cleanup.stop()


def test_a_rule_set_meanwhile_is_applied_at_the_next_check(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    later = _week_later(controller)
    checking = AudioCleanup(later._s, later.runs, later.actions, later._settings, every_s=0.0)

    checking.start()
    try:
        later._settings.update(delete_audio_after="7d")
        wait_until(lambda: _audio_deleted(later, run_id))
    finally:
        checking.stop()


def test_a_save_folder_that_cannot_be_read_is_looked_at_again(
    controller: AppController, caplog: pytest.LogCaptureFixture
) -> None:
    run_id = transcribed_run(controller)
    store = controller._s.settings_store
    store.save(store.load().model_copy(update={"delete_audio_after": "7d"}))
    later = _week_later(controller)
    switches = fakes_of(controller).store.switches
    switches.runs_error = OSError("The network path was not found")

    later.cleanup.start()
    try:
        wait_until(lambda: "The network path was not found" in caplog.text)
        switches.runs_error = None
        later.cleanup.soon()
        wait_until(lambda: _audio_deleted(later, run_id))
    finally:
        later.cleanup.stop()
