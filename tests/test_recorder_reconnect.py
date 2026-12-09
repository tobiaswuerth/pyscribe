"""Devices lost while recording: reported lost, opened again, or told why they stay lost."""

import logging
from pathlib import Path

import pytest
from fakes import FakeBackend, FakeClock
from recorder_harness import RATE, recorder_env, track_audio

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.recorder import Recorder
from pyscribe.audio.session import LOST_AFTER_S
from pyscribe.storage.runs import RunStore


@pytest.fixture
def env(tmp_path: Path) -> tuple[Recorder, FakeBackend, FakeClock, RunStore]:
    return recorder_env(tmp_path)


def test_a_device_that_cannot_be_opened_at_start_is_lost_and_recorded_once_it_opens(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, store = env
    mic, out = backend.devices
    backend.fail_open.add(mic.id)

    with caplog.at_level(logging.INFO, logger="pyscribe.audio.track_streams"):
        run_id = recorder.start([mic, out])  # the headset was unplugged since the last refresh

        status = recorder.status()
        assert status.devices == {mic.id, out.id}
        assert status.lost == {mic.id}
        assert "busy" in status.lost_reasons[mic.id]
        backend.fail_open.clear()
        clock.advance(RECONNECT_EVERY_S)
        recorder.pump()

    assert [r.getMessage() for r in caplog.records] == [
        "Cannot open Mic A, will try again: Device Mic A is busy",
        "Opened Mic A again",
    ]
    backend.emit(mic.id, 0.5, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()
    info = recorder.stop()
    assert [t.label for t in info.tracks] == ["Mic", "System"]
    assert len(track_audio(store, run_id, info.tracks[0].file)) == round(info.duration_s * RATE)


def test_microphone_that_stops_delivering_is_reported_lost(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])
    backend.emit(mic.id, 0.5, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()

    clock.advance(LOST_AFTER_S + 0.5)  # e.g. the USB headset was unplugged
    recorder.pump()

    # A silent loopback device delivering nothing is normal; a silent microphone is not.
    assert recorder.status().lost == {mic.id}
    backend.emit(mic.id, 0.1, at=clock.now())
    recorder.pump()
    assert recorder.status().lost == frozenset()
    recorder.stop()


def test_stream_that_died_is_reported_lost(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, _, _ = env
    out = backend.devices[1]
    recorder.start([out])

    backend.streams[out.id].active = False

    assert recorder.status().lost == {out.id}
    recorder.stop()


def test_a_device_that_comes_back_is_recorded_again_on_the_same_track(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.5)
    recorder.pump()

    backend.streams[mic.id].active = False  # e.g. a headset dongle re-enumerated in a call
    backend.fail_open.add(mic.id)
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    assert recorder.status().lost == {mic.id}

    backend.fail_open.discard(mic.id)
    unplugged, attempts = backend.streams[mic.id], len(backend.opened)
    clock.advance(RECONNECT_EVERY_S / 2)
    recorder.pump()
    assert len(backend.opened) == attempts  # too soon after the failed attempt
    clock.advance(RECONNECT_EVERY_S / 2)
    recorder.pump()
    assert backend.streams[mic.id].active  # opened again
    assert unplugged.closed
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now(), value=0.25)
    recorder.pump()
    assert recorder.status().lost == frozenset()  # back once audio arrives
    info = recorder.stop()

    [track] = info.tracks
    frames = track_audio(store, run_id, track.file)
    assert len(frames) == round((2.0 + 2 * RECONNECT_EVERY_S) * RATE)
    assert frames[:1000] == pytest.approx(0.5, abs=1e-3)
    assert frames[1000:-1000] == pytest.approx(0.0)  # the gap stays aligned with silence
    assert frames[-1000:] == pytest.approx(0.25, abs=1e-3)


def test_a_device_that_delivers_is_never_opened_again(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic, out = backend.devices
    recorder.start([mic, out])

    for _ in range(3):
        clock.advance(RECONNECT_EVERY_S)
        backend.emit(mic.id, 0.1, at=clock.now())
        recorder.pump()

    assert len(backend.opened) == 2
    recorder.stop()


def test_a_reconnect_opens_the_device_as_the_backend_lists_it_now(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    relisted = mic.model_copy(update={"channels": 4})
    backend.devices[0] = relisted
    backend.streams[mic.id].active = False

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert backend.streams[mic.id].device == relisted
    recorder.stop()


@pytest.mark.parametrize("listing", ["fails", "forgets the device"])
def test_a_reconnect_falls_back_to_the_known_device_when_it_is_not_listed(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], listing: str
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    if listing == "fails":
        backend.list_error = OSError("the host API is restarting")
    else:
        backend.devices.clear()

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert backend.streams[mic.id].device == mic  # the backend decides whether it still opens
    assert recorder.status().error is None
    recorder.stop()


def test_a_device_that_returns_at_another_rate_is_lost_and_the_reason_is_reported(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, store = env
    mic = backend.devices[0]
    run_id = recorder.start([mic])
    clock.advance(1.0)
    backend.emit(mic.id, 1.0, at=clock.now())
    recorder.pump()
    attempts = len(backend.opened)
    backend.devices[0] = mic.model_copy(update={"sample_rate": 2 * RATE})
    backend.streams[mic.id].active = False

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            clock.advance(RECONNECT_EVERY_S)
            recorder.pump()

    status = recorder.status()
    assert status.lost == {mic.id}
    reason = status.lost_reasons[mic.id]
    assert reason == (
        f"Mic A now runs at {2 * RATE} Hz, not the {RATE} Hz of its track. A track keeps one rate, "
        "so it stays silent until the device is set back; start a new recording to capture it at "
        "the new rate."
    )
    assert len(backend.opened) == attempts  # a track cannot change its rate, so no stream is opened
    assert [r.message for r in caplog.records].count(reason) == 1  # said once, not every retry

    backend.devices[0] = mic  # the device is set back to the rate the track has
    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()
    assert backend.streams[mic.id].active
    assert recorder.status().lost_reasons == {}
    info = recorder.stop()
    assert len(track_audio(store, run_id, info.tracks[0].file)) == round(info.duration_s * RATE)


def test_a_listed_device_that_cannot_be_opened_again_says_why_once(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore], caplog: pytest.LogCaptureFixture
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.fail_open.add(mic.id)  # as WASAPI refuses a rate the device no longer has

    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            clock.advance(RECONNECT_EVERY_S)
            recorder.pump()

    assert (
        "is present but cannot be opened: Device Mic A is busy"
        in (recorder.status().lost_reasons[mic.id])
    )
    assert len(caplog.records) == 1
    recorder.stop()


def test_a_device_that_is_not_listed_any_more_is_just_unplugged(
    env: tuple[Recorder, FakeBackend, FakeClock, RunStore],
) -> None:
    recorder, backend, clock, _ = env
    mic = backend.devices[0]
    recorder.start([mic])
    backend.streams[mic.id].active = False
    backend.fail_open.add(mic.id)
    backend.devices.clear()

    clock.advance(RECONNECT_EVERY_S)
    recorder.pump()

    assert recorder.status().lost == {mic.id}
    assert recorder.status().lost_reasons == {}
    recorder.stop()
