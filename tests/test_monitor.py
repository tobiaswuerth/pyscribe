import logging
import threading

import pytest
from fakes import FakeBackend, FakeClock, frequent_thread_switches, make_device
from hang_guards import WAIT_S, guarded, joined, wait_until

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


def test_only_the_watched_devices_get_a_stream_as_the_set_changes(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, _ = setup

    monitor.watch([MIC])
    assert [s.device for s in backend.opened] == [MIC]

    monitor.watch([OUT])
    assert [s.device for s in backend.opened if s.active] == [OUT]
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
            joined(thread)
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
    _revive(monitor)
    assert MIC.id in monitor.problems()

    backend.fail_open.discard(MIC.id)
    _revive(monitor)  # too soon: devices are not hammered with open attempts
    assert MIC.id in monitor.problems()
    unplugged = backend.streams[MIC.id]
    clock.advance(RECONNECT_EVERY_S)
    _revive(monitor)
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


def _revive(monitor: LevelMonitor) -> None:
    monitor.revive()
    for thread in [t for t in threading.enumerate() if t.name == "meter-revive"]:
        joined(thread)


def _unplug(monitor: LevelMonitor, backend: FakeBackend, clock: FakeClock) -> None:
    monitor.watch([MIC])
    backend.streams[MIC.id].active = False
    clock.advance(RECONNECT_EVERY_S)


def test_a_slow_open_does_not_hold_up_revive_levels_or_problems(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    unplugged = backend.streams[MIC.id]
    backend.slow_open = release = threading.Event()
    try:
        guarded(monitor.revive)
        assert backend.opening.wait(WAIT_S)

        guarded(monitor.levels)
        guarded(monitor.problems)
        guarded(monitor.revive)
    finally:
        release.set()

    wait_until(
        lambda: backend.streams[MIC.id] is not unplugged,
        what="the unplugged microphone's stream to be replaced",
    )
    assert backend.streams[MIC.id].active
    assert unplugged.closed
    assert len(backend.opened) == 2


def test_revive_does_not_wait_for_a_watch_that_is_opening(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    unplugged = backend.streams[MIC.id]
    backend.slow_open = release = threading.Event()
    watcher = threading.Thread(target=monitor.watch, args=([MIC, OUT],), daemon=True)
    watcher.start()
    try:
        assert backend.opening.wait(WAIT_S)

        guarded(monitor.revive)
    finally:
        release.set()
        joined(watcher)

    wait_until(
        lambda: backend.streams[MIC.id] is not unplugged,
        what="the unplugged microphone's stream to be replaced",
    )
    assert backend.streams[MIC.id].active
    assert backend.streams[OUT.id].active


def test_a_stream_opened_for_a_meter_that_was_dropped_meanwhile_is_closed(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([MIC, OUT])
    backend.streams[MIC.id].active = False
    clock.advance(RECONNECT_EVERY_S)
    backend.slow_open = release = threading.Event()
    try:
        monitor.revive()
        assert backend.opening.wait(WAIT_S)
        monitor.watch([OUT])
    finally:
        release.set()

    wait_until(lambda: len(backend.opened) == 3, what="the third stream to be opened")
    wait_until(
        lambda: not any(s.active for s in backend.opened if s.device.id == MIC.id),
        what="the microphone's streams to be inactive",
    )
    assert set(monitor.levels()) == {OUT.id}


def test_a_device_that_stays_unavailable_is_warned_about_once_per_state_change(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock], caplog: pytest.LogCaptureFixture
) -> None:
    monitor, backend, clock = setup
    backend.fail_open.add(MIC.id)

    with caplog.at_level(logging.WARNING):
        monitor.watch([MIC])
        for _ in range(3):
            clock.advance(RECONNECT_EVERY_S)
            _revive(monitor)
        assert len(caplog.records) == 1  # not every two seconds for ever

        backend.fail_open.discard(MIC.id)
        clock.advance(RECONNECT_EVERY_S)
        _revive(monitor)
        assert monitor.problems() == {}
        backend.streams[MIC.id].active = False
        backend.fail_open.add(MIC.id)
        clock.advance(RECONNECT_EVERY_S)
        _revive(monitor)

    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.WARNING]
    assert all("Mic A" in r.message and "busy" in r.message for r in caplog.records)


def test_a_meter_is_reopened_with_the_device_as_the_backend_lists_it_now(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    relisted = MIC.model_copy(update={"sample_rate": 2 * MIC.sample_rate})
    backend.devices[0] = relisted

    _revive(monitor)

    assert backend.streams[MIC.id].device == relisted


def test_problems_are_always_messages_while_meters_open_and_fail(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    monitor.watch([MIC])
    stop = threading.Event()
    snapshots: list[dict[str, str]] = []

    def toggle() -> None:
        while not stop.is_set():
            backend.fail_open.symmetric_difference_update({MIC.id})
            if MIC.id in backend.streams and backend.streams[MIC.id].active:
                backend.streams[MIC.id].active = False
            clock.advance(RECONNECT_EVERY_S)
            monitor.revive()

    def read() -> None:
        while not stop.is_set():
            snapshots.append(monitor.problems())

    with frequent_thread_switches():
        threads = [threading.Thread(target=toggle), threading.Thread(target=read)]
        for thread in threads:
            thread.start()
        try:
            wait_until(
                lambda: len(snapshots) > 2000 and any(snapshots),
                what="more than 2000 snapshots, some with a problem",
            )
        finally:
            stop.set()
            for thread in threads:
                joined(thread)

    assert any(snapshots)
    assert all(isinstance(m, str) for snapshot in snapshots for m in snapshot.values())


def test_the_thread_that_reopens_a_device_cannot_keep_the_process_alive(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    before = set(threading.enumerate())
    backend.slow_open = release = threading.Event()
    try:
        guarded(monitor.revive)
        assert backend.opening.wait(WAIT_S)

        started = [t for t in threading.enumerate() if t not in before]
        assert started
        assert all(t.daemon for t in started)
    finally:
        release.set()
    wait_until(lambda: backend.streams[MIC.id].active, what="the microphone's stream to be active")


def test_a_reopen_that_takes_longer_than_the_retry_interval_leaks_no_stream(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    backend.slow_open = release = threading.Event()
    try:
        monitor.revive()
        assert backend.opening.wait(WAIT_S)
        clock.advance(RECONNECT_EVERY_S)

        monitor.revive()  # the first reopen is still in flight: no second one for this meter
    finally:
        release.set()

    wait_until(lambda: backend.streams[MIC.id].active, what="the microphone's stream to be active")
    assert monitor.problems() == {}
    monitor.close()
    assert len(backend.opened) == 2
    assert not [s for s in backend.opened if s.active]


def test_revive_does_not_wait_for_the_device_it_reopens(
    setup: tuple[LevelMonitor, FakeBackend, FakeClock],
) -> None:
    monitor, backend, clock = setup
    _unplug(monitor, backend, clock)
    backend.slow_open = release = threading.Event()
    try:
        guarded(monitor.revive)
    finally:
        release.set()
    wait_until(lambda: backend.streams[MIC.id].active, what="the microphone's stream to be active")
