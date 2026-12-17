import threading
from collections.abc import Iterator
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import override

import pytest
from controller_harness import fakes_of, rebuilt, running_controller, transcribed_run
from fake_services import SwitchFolderLock
from fakes import FakeClock
from hang_guards import Watched, started_pid, wait_until
from jobs_harness import events_until_finished
from samples import NOW

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.api import EngineRequest
from pyscribe.engine.process import EngineHost
from pyscribe.ui.control.cleanup import AudioCleanup
from pyscribe.ui.control.controller import AppController

MOVING_REFUSED = (
    "Wait for the summary or the import (or other work on the recordings) to finish before "
    "changing the folder."
)


@pytest.fixture
def controller(tmp_path: Path) -> Iterator[AppController]:
    with running_controller(tmp_path, FakeClock()) as running:
        yield running


def _week_later(controller: AppController) -> AppController:
    return rebuilt(replace(controller._s, now=lambda: NOW + timedelta(days=8)))


def _thread_names() -> set[str]:
    return {thread.name for thread in threading.enumerate()}


def _audio_deleted(controller: AppController, run_id: str) -> bool:
    return controller._s.store.load_info(run_id).audio_deleted


def test_at_the_start_the_rule_deletes_what_it_finds_due(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    store = controller._s.settings_store
    store.save(store.load().model_copy(update={"delete_audio_after": "7d"}))
    later = _week_later(controller)

    later.cleanup.start()
    try:
        wait_until(lambda: _audio_deleted(later, run_id), what="the audio to be deleted")
    finally:
        later.cleanup.stop()


def test_with_the_audio_kept_a_look_does_not_read_the_recordings(
    controller: AppController,
) -> None:
    transcribed_run(controller)
    listings = fakes_of(controller).store.switches.listing_threads
    before = len(listings)

    assert controller.cleanup.clean_up() == 0
    assert len(listings) == before


def test_a_rule_set_meanwhile_is_applied_at_the_next_check(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    later = _week_later(controller)
    checking = AudioCleanup(later.several, later._settings, every_s=0.0)

    checking.start()
    try:
        later._settings.update(delete_audio_after="7d")
        wait_until(lambda: _audio_deleted(later, run_id), what="the audio to be deleted")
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
        wait_until(
            lambda: "The network path was not found" in caplog.text,
            what="the log to name the unreachable network path",
        )
        switches.runs_error = None
        later.cleanup.soon()
        wait_until(
            lambda: _audio_deleted(later, run_id),
            what="the audio to be deleted after the folder came back",
        )
    finally:
        later.cleanup.stop()


def test_shutting_down_ends_the_background_threads(controller: AppController) -> None:
    workers = {"automation", "audio-cleanup"}
    controller.automatic.start()
    controller.cleanup.start()
    assert workers <= _thread_names()

    controller.shutdown()

    wait_until(lambda: not workers & _thread_names(), what="the audio workers to end")


class _Witness(SwitchFolderLock):
    def __init__(self, folder: Path) -> None:
        super().__init__(folder)
        self.running_at_close: set[str] | None = None

    @override
    def close(self) -> None:
        self.running_at_close = _thread_names()
        super().close()


def test_shutting_down_ends_the_background_threads_before_it_lets_go_of_the_folder(
    controller: AppController, tmp_path: Path
) -> None:
    lock = _Witness(tmp_path / "witnessed")
    controller = rebuilt(replace(controller._s, folder_lock=lock))
    controller.automatic.start()
    controller.cleanup.start()

    controller.shutdown()

    assert lock.running_at_close is not None
    assert not {"automation", "audio-cleanup"} & lock.running_at_close


def test_shutting_down_ends_the_engine_and_its_models(controller: AppController) -> None:
    engine = EngineHost("engine_targets:echo")
    job = engine.start(EngineRequest(tracks=("a.flac",), options=TranscriptionOptions()))
    process = Watched(started_pid(job._engine.process))
    events_until_finished(job)

    rebuilt(replace(controller._s, engine=engine)).shutdown()

    assert process.ends()


def test_a_transcription_starting_meanwhile_keeps_the_audio(controller: AppController) -> None:
    run_id = transcribed_run(controller)
    later = _week_later(controller)
    later._settings.update(delete_audio_after="7d")
    deleted: list[int] = []
    fakes_of(later).jobs.switches.before_enqueue = lambda: deleted.append(later.cleanup.clean_up())

    later.actions.transcribe(run_id)

    assert deleted == [0]
    assert not _audio_deleted(later, run_id)
    assert later.runs.statuses()[run_id].state is JobState.QUEUED


def test_the_save_folder_stays_while_audio_is_deleted(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = transcribed_run(controller)
    later = _week_later(controller)
    later._settings.update(delete_audio_after="7d")
    other = tmp_path / "elsewhere"
    other.mkdir()
    refused: list[str] = []

    def switch() -> None:
        try:
            later.folder.change(other)
        except InvalidTransitionError as error:
            refused.append(str(error))

    fakes_of(later).store.switches.after_listing = switch

    assert later.cleanup.clean_up() == 1
    assert _audio_deleted(later, run_id)
    assert refused == [MOVING_REFUSED]
