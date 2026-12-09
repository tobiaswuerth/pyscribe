"""The controller recording: starting, stopping, and ending the app mid-recording."""

import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import MIC, SPEAKERS, backend_of, running_controller, transcribed_run
from fakes import (
    WAIT_S,
    FakeBackend,
    FakeClock,
    make_device,
    returns_within,
    threads_end,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RunInfo
from pyscribe.ui.control.actions import STOP_FIRST
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.outcome import Outcome


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_unplugged_selected_device_is_skipped_when_recording(controller: AppController) -> None:
    run_id = controller.recording.start()

    assert controller.recording.status().devices == {MIC.id}
    assert run_id
    controller.recording.stop()


@pytest.mark.parametrize("listing", ["look_for", "refresh"])
def test_a_recording_started_while_devices_are_listed_records_what_was_found(
    controller: AppController, listing: str
) -> None:
    backend = backend_of(controller)
    headset = make_device("Example Headset")
    controller.devices.selected.add(headset.id)
    backend.devices.append(headset)  # it came back; a look is about to find it
    backend.slow_list = release = threading.Event()

    with threads_end():
        look = threading.Thread(target=getattr(controller.devices, listing))
        look.start()
        assert backend.listing.wait(WAIT_S)
        start = threading.Thread(target=controller.recording.start)
        start.start()
        try:
            assert not returns_within(start.join, 0.2)  # it waits for the list being read
        finally:
            release.set()

    assert controller.recording.status().devices == {MIC.id, headset.id}
    controller.recording.stop()


def test_devices_are_not_looked_for_while_a_recording_starts(controller: AppController) -> None:
    backend = backend_of(controller)
    backend.slow_open = release = threading.Event()

    with threads_end():
        start = threading.Thread(target=controller.recording.start)
        start.start()
        try:
            assert backend.opening.wait(WAIT_S)
            lists = backend.lists
            assert returns_within(controller.devices.look_for)  # skipped, not waited for
            assert backend.lists == lists
        finally:
            release.set()

    controller.recording.stop()


def test_a_look_claimed_before_a_recording_started_lists_nothing(
    controller: AppController,
) -> None:
    controller.recording.start()
    lists = backend_of(controller).lists

    controller.devices.look_for()

    assert backend_of(controller).lists == lists  # the list keeps the devices being recorded
    controller.recording.stop()


def test_shutdown_stops_the_jobs_even_if_the_recording_cannot_be_saved(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    controller.recording.start()
    jobs_stopped: list[bool] = []

    def disk_full() -> RunInfo:
        msg = "No space left on device"
        raise OSError(msg)

    monkeypatch.setattr(controller._s.recorder, "stop", disk_full)
    monkeypatch.setattr(controller._s.jobs, "shutdown", lambda: jobs_stopped.append(True))

    with pytest.raises(OSError, match="No space"):
        controller.shutdown()

    assert jobs_stopped == [True]  # otherwise the engine process keeps the GPU


def test_only_present_devices_can_be_recorded(controller: AppController) -> None:
    assert controller.recording.recordable() == [MIC]  # "gone" stays selected for when it returns

    controller.devices.toggle(MIC.id)

    assert controller.recording.recordable() == []


def test_a_device_can_be_unticked_while_recording(controller: AppController) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    backend.devices.append(SPEAKERS)
    controller.devices.refresh()
    controller.recording.start()
    controller.devices.toggle(SPEAKERS.id)

    controller.devices.toggle(MIC.id)

    assert controller.recording.status().devices == {SPEAKERS.id}
    assert MIC.id not in controller.devices.selected
    controller.recording.stop()


def test_the_last_recording_device_cannot_be_unticked_while_recording(
    controller: AppController,
) -> None:
    run_id = controller.recording.start()

    with pytest.raises(InvalidTransitionError, match=r"at least one device.*Stop the recording"):
        controller.devices.toggle(MIC.id)

    assert controller.recording.status().devices == {MIC.id}
    assert MIC.id in controller.devices.selected
    assert controller.recording.stop().info.id == run_id
    controller.devices.toggle(MIC.id)  # between recordings nothing is refused
    assert MIC.id not in controller.devices.selected


def test_recording_needs_a_selected_device(controller: AppController) -> None:
    controller.devices.toggle(MIC.id)

    with pytest.raises(ValueError, match="Select at least one"):
        controller.recording.start()

    assert controller.recording.status().run_id is None


def test_shutdown_of_an_idle_app_stops_the_jobs_without_a_recording(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_stopped: list[bool] = []
    monkeypatch.setattr(controller._s.jobs, "shutdown", lambda: jobs_stopped.append(True))

    controller.shutdown()

    assert jobs_stopped == [True]
    assert controller.recording.status().run_id is None


def test_shutdown_closes_the_level_meters(
    controller: AppController, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[bool] = []
    monkeypatch.setattr(controller._s.monitor, "close", lambda: closed.append(True))

    controller.shutdown()

    assert closed == [True]


def test_closing_during_a_recording_queues_its_transcription(controller: AppController) -> None:
    run_id = controller.recording.start()

    controller.shutdown()

    status = controller.runs.statuses()[run_id]
    assert status.state is JobState.QUEUED  # the next start marks it, so it is not forgotten


def test_a_change_to_the_recordings_is_counted_for_every_window(
    controller: AppController,
) -> None:
    run_id = transcribed_run(controller)
    before = controller.guard.revision

    controller.actions.set_title(run_id, "Plan")
    controller.actions.delete_audio(run_id)
    controller.actions.delete_run(run_id)

    assert controller.guard.revision == before + 3


def test_a_recording_still_being_recorded_is_neither_transcribed_nor_archived(
    controller: AppController,
) -> None:
    run_id = controller.recording.start()

    queued = controller.several.transcribe([run_id])
    archived = controller.several.set_archived([run_id], archived=True)
    controller.recording.stop()

    assert queued == Outcome(done=(), skipped=((run_id, STOP_FIRST),))
    assert archived == Outcome(done=(), skipped=((run_id, STOP_FIRST),))
