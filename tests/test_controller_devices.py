import itertools
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest
from controller_harness import backend_of, running_controller
from fakes import FakeBackend, FakeClock
from hang_guards import wait_until
from samples import MIC, SPEAKERS

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.devices import LOOK_FIRST_S, LOOK_LONGEST_S, DevicesBusyError


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def _looks(controller: AppController, clock: FakeClock, seconds: int) -> list[float]:
    looked: list[float] = []
    for _ in range(seconds):
        if controller.devices.claim_look():
            looked.append(clock.now())
        clock.advance(1.0)
    return looked


def test_missing_devices_are_looked_for_ever_more_rarely(
    controller: AppController, clock: FakeClock
) -> None:
    start = clock.now()

    looked = _looks(controller, clock, 120)

    assert looked[0] - start == LOOK_FIRST_S
    gaps = [later - earlier for earlier, later in itertools.pairwise(looked)]
    assert gaps == [
        2 * LOOK_FIRST_S,
        4 * LOOK_FIRST_S,
        LOOK_LONGEST_S,
        LOOK_LONGEST_S,
        LOOK_LONGEST_S,
    ]


def test_another_device_going_missing_is_looked_for_soon(
    controller: AppController, clock: FakeClock
) -> None:
    _looks(controller, clock, 120)
    controller.devices.selected.add("input:Example Headset")
    start = clock.now()

    looked = _looks(controller, clock, 10)

    assert looked[0] - start == LOOK_FIRST_S


def test_devices_are_not_looked_for_while_recording(
    controller: AppController, clock: FakeClock
) -> None:
    controller.recording.start()

    assert _looks(controller, clock, 60) == []
    controller.recording.stop()
    assert controller.devices.claim_look()


def test_nothing_is_looked_for_when_every_selected_device_is_plugged_in(
    controller: AppController, clock: FakeClock
) -> None:
    controller.devices.selected.discard("gone")

    assert _looks(controller, clock, 60) == []


def test_a_device_list_that_cannot_be_read_on_a_look_is_reported_not_raised(
    controller: AppController,
) -> None:
    backend_of(controller).list_error = OSError("the host API is restarting")

    controller.devices.look_for()

    assert controller.devices.error == "the host API is restarting"


def test_unknown_device_is_explained(controller: AppController) -> None:
    with pytest.raises(ValueError, match="no longer available"):
        controller.devices.toggle("input:Unplugged")


def test_failed_refresh_keeps_the_meters_running(controller: AppController) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    backend.list_error = OSError("audio service restarting")

    with pytest.raises(OSError, match="restarting"):
        controller.devices.refresh()

    assert controller.devices.levels() == {MIC.id: 0.0}


def test_every_device_is_metered_whether_selected_or_not(controller: AppController) -> None:
    """Seeing which device is active helps choosing the right one to record."""
    backend = cast("FakeBackend", controller._s.backend)
    backend.devices.append(SPEAKERS)
    controller.devices.refresh()

    def metered() -> set[str]:
        return {s.device.id for s in backend.opened if s.active}

    assert metered() == {MIC.id, SPEAKERS.id}
    controller.devices.toggle(SPEAKERS.id)
    controller.devices.toggle(MIC.id)
    assert metered() == {MIC.id, SPEAKERS.id}


def test_levels_reopen_a_meter_whose_device_came_back(
    controller: AppController, clock: FakeClock
) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    dropped = backend.streams[MIC.id]
    dropped.active = False  # unplugged, or reset by a call app
    clock.advance(RECONNECT_EVERY_S)

    controller.devices.levels()  # the meter reopens on its own thread, so the UI tick never waits

    wait_until(
        lambda: backend.streams[MIC.id] is not dropped,
        what="the unplugged microphone's stream to be replaced",
    )
    assert dropped.closed
    assert backend.streams[MIC.id].active


def test_the_audio_devices_that_could_not_be_listed_are_remembered(
    controller: AppController,
) -> None:
    backend = controller._s.backend
    assert isinstance(backend, FakeBackend)
    assert [controller.devices.error] == [None]
    backend.list_error = OSError("sound server is down")

    with pytest.raises(OSError, match="sound server"):
        controller.devices.refresh()
    assert controller.devices.error == "sound server is down"

    backend.list_error = None
    controller.devices.refresh()
    assert controller.devices.error is None


def test_no_listing_problem_is_reported_before_the_devices_were_listed(
    controller: AppController,
) -> None:
    fresh = AppController(controller._s, controller._s.settings_store.load())
    assert fresh.devices.error is None


def test_the_device_list_is_not_replaced_while_recording(controller: AppController) -> None:
    controller.recording.start()
    listed = list(controller.devices.listed)
    backend_of(controller).devices = [MIC, SPEAKERS]

    with pytest.raises(DevicesBusyError, match="once the recording is stopped"):
        controller.devices.refresh()

    assert controller.devices.listed == listed
    assert MIC.id in controller.devices.levels()
    assert SPEAKERS.id not in controller.devices.levels()
    controller.recording.stop()
    controller.devices.refresh()
    assert controller.devices.listed == [MIC, SPEAKERS]
