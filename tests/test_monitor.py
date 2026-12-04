import threading

import pytest
from fakes import FakeBackend, FakeClock, frequent_thread_switches, make_device

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.monitor import LevelMonitor
from pyscribe.domain.devices import DeviceKind, meter_level

MIC = make_device("Mic A", DeviceKind.INPUT)
OUT = make_device("Speakers B", DeviceKind.OUTPUT)


@pytest.fixture
def setup() -> tuple[LevelMonitor, FakeBackend, FakeClock]:
    backend = FakeBackend(devices=[MIC, OUT])
    clock = FakeClock()
    return LevelMonitor(backend, clock=clock), backend, clock


def test_levels_show_recent_audio_of_every_watched_device(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([MIC, OUT])

    backend.streams[MIC.id].emit(0.02, at=clock.now(), value=0.1)

    assert monitor.levels() == {MIC.id: pytest.approx(meter_level(0.1)), OUT.id: 0.0}


def test_level_is_the_loudest_block_of_the_last_moment(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([MIC])
    stream = backend.streams[MIC.id]

    stream.emit(0.02, at=clock.now(), value=0.5)
    clock.advance(0.05)
    stream.emit(0.02, at=clock.now(), value=0.01)

    assert monitor.levels()[MIC.id] == pytest.approx(meter_level(0.5))


def test_level_falls_to_zero_when_a_device_goes_quiet(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([OUT])
    backend.streams[OUT.id].emit(0.02, at=clock.now(), value=0.5)

    clock.advance(1.0)  # loopback devices deliver nothing while nothing plays

    assert monitor.levels()[OUT.id] == 0.0


def test_watch_replaces_the_device_set(setup: tuple[LevelMonitor, FakeBackend, FakeClock]) -> None:
    monitor, backend, _ = setup
    monitor.watch([MIC, OUT])
    first_mic_stream = backend.streams[MIC.id]

    monitor.watch([OUT])

    assert not first_mic_stream.active
    assert set(monitor.levels()) == {OUT.id}


def test_a_device_that_cannot_be_opened_is_reported_not_fatal(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, _ = setup
    backend.fail_open.add(MIC.id)

    monitor.watch([MIC, OUT])

    assert "busy" in monitor.problems()[MIC.id]
    assert OUT.id not in monitor.problems()
    assert backend.streams[OUT.id].active


def test_close_stops_every_stream(setup: tuple[LevelMonitor, FakeBackend, FakeClock]) -> None:
    monitor, backend, _ = setup
    monitor.watch([MIC, OUT])

    monitor.close()

    assert not any(s.active for s in backend.streams.values())
    assert monitor.levels() == {}


def test_concurrent_refreshes_leave_no_stream_running(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, _ = setup

    def refresh_repeatedly() -> None:
        for _ in range(300):
            monitor.close()
            monitor.watch([MIC, OUT])

    with frequent_thread_switches():
        threads = [threading.Thread(target=refresh_repeatedly) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
    monitor.close()

    assert not [s.device.name for s in backend.opened if s.active]


def test_a_meter_whose_device_comes_back_moves_again(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([MIC])
    backend.streams[MIC.id].active = False  # unplugged, or re-enumerated by a call app
    backend.fail_open.add(MIC.id)

    clock.advance(RECONNECT_EVERY_S)
    monitor.revive()
    assert MIC.id in monitor.problems()

    backend.fail_open.discard(MIC.id)
    monitor.revive()  # too soon: devices are not hammered with open attempts
    assert MIC.id in monitor.problems()
    unplugged = backend.streams[MIC.id]
    clock.advance(RECONNECT_EVERY_S)
    monitor.revive()
    assert unplugged.closed
    backend.streams[MIC.id].emit(0.02, at=clock.now(), value=0.1)

    assert monitor.problems() == {}
    assert monitor.levels()[MIC.id] == pytest.approx(meter_level(0.1))


def test_dropping_a_device_that_never_opened_leaves_the_others_running(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, _ = setup
    backend.fail_open.add(MIC.id)
    monitor.watch([MIC, OUT])

    monitor.watch([OUT])

    assert backend.streams[OUT.id].active
    assert set(monitor.levels()) == {OUT.id}
    assert monitor.problems() == {}
