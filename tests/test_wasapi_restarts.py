"""Restarts of PortAudio that reach a device set up again: how often, and the other streams."""

import itertools
import threading
from collections.abc import Callable

import pytest
from fake_audio_libs import is_active
from fakes import WAIT_S, FakeClock, frequent_thread_switches, returns_within, threads_end
from wasapi_harness import LOOPBACK, MIC, headset, wasapi_backend

from pyscribe.audio.backend import RECONNECT_EVERY_S
from pyscribe.audio.restarting import RESTART_WAIT_MAX_S, RESTART_WAIT_S


def test_a_device_that_never_opens_restarts_portaudio_ever_more_rarely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    world.refused.add(MIC)  # held by another app, say
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    backend.open_stream(speaker, lambda *_: None)  # a restart interrupts it every time

    restarted_at: list[float] = []
    for _ in range(60):  # two minutes of retries
        starts = len(world.instances)
        with pytest.raises(OSError, match="Unanticipated host error"):
            backend.open_stream(mic, lambda *_: None)
        if len(world.instances) > starts:
            restarted_at.append(clock.now())
        clock.advance(RECONNECT_EVERY_S)

    gaps = [later - earlier for earlier, later in itertools.pairwise(restarted_at)]
    longest = RESTART_WAIT_MAX_S
    assert gaps == [
        RESTART_WAIT_S,
        2 * RESTART_WAIT_S,
        4 * RESTART_WAIT_S,
        longest,
        longest,
        longest,
    ]


def test_once_a_restart_opens_the_device_the_waits_start_short_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    world.refused.add(MIC)
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    backend.open_stream(speaker, lambda *_: None)
    for _ in range(4):  # each restart in vain makes the next wait longer, up to the longest
        with pytest.raises(OSError, match="Unanticipated host error"):
            backend.open_stream(mic, lambda *_: None)
        clock.advance(RESTART_WAIT_MAX_S)
    world.refused.clear()
    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)  # opens after a restart

    world.refused.add(MIC)
    world.set_up_again(MIC)
    with pytest.raises(OSError, match="Unanticipated host error"):
        backend.open_stream(mic, lambda *_: None)
    clock.advance(RESTART_WAIT_S)
    starts = len(world.instances)
    with pytest.raises(OSError, match="Unanticipated host error"):
        backend.open_stream(mic, lambda *_: None)

    assert len(world.instances) == starts + 1  # after the first wait again, not the longest


def test_a_restart_opens_again_only_the_streams_still_held(monkeypatch: pytest.MonkeyPatch) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    closed = backend.open_stream(speaker, lambda *_: None)
    closed.close()
    held = backend.open_stream(mic, lambda *_: None)

    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)

    assert [s.device for s in world.streams if not s.closed] == [MIC, MIC]
    assert is_active(held)
    assert not is_active(closed)
    closed.close()  # still harmless


def test_a_stream_whose_device_is_gone_after_a_restart_is_left_to_its_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    away = world.unplug(LOOPBACK)

    world.set_up_again(MIC)
    backend.open_stream(mic, lambda *_: None)

    assert not is_active(playing)  # its holder sees it gone and opens it again later
    world.plug(away)
    assert is_active(backend.open_stream(speaker, lambda *_: None))
    playing.close()


def test_a_restart_that_fails_leaves_every_stream_to_its_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    clock = FakeClock()
    backend = wasapi_backend(monkeypatch, world, clock)
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    world.set_up_again(MIC)
    world.start_error = OSError(-9996, "Invalid device")

    with pytest.raises(OSError, match="Invalid device"):
        backend.open_stream(mic, lambda *_: None)

    assert not is_active(playing)
    world.start_error = None
    clock.advance(RESTART_WAIT_S)
    assert is_active(backend.open_stream(mic, lambda *_: None))
    assert is_active(backend.open_stream(speaker, lambda *_: None))


def test_a_stream_being_opened_again_by_a_restart_counts_as_active_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    world.set_up_again(MIC)
    world.may_start.clear()
    world.starting.clear()

    with threads_end():
        opener = threading.Thread(target=backend.open_stream, args=(mic, lambda *_: None))
        opener.start()
        try:
            assert world.starting.wait(WAIT_S)
            # Its holder neither waits for the restart nor takes it for gone and reopens it.
            assert returns_within(lambda: is_active(playing))
            assert is_active(playing)
        finally:
            world.may_start.set()

    assert is_active(playing)


def test_restarts_while_holders_poll_open_and_close_streams_leave_nothing_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = headset()
    backend = wasapi_backend(monkeypatch, world, FakeClock())
    mic, speaker = backend.list_devices()
    playing = backend.open_stream(speaker, lambda *_: None)
    errors: list[BaseException] = []
    stop = threading.Event()

    def keep(action: Callable[[], object]) -> None:
        while not stop.is_set():
            try:
                action()
            except (OSError, KeyError, AssertionError) as error:  # what misuse of the fake raises
                errors.append(error)
                return

    def churn() -> None:
        backend.open_stream(speaker, lambda *_: None).close()

    with frequent_thread_switches(), threads_end():
        helpers = [
            threading.Thread(target=keep, args=(lambda: playing.active,)),
            threading.Thread(target=keep, args=(churn,)),
        ]
        for helper in helpers:
            helper.start()
        try:
            for _ in range(200):
                world.set_up_again(MIC)
                backend.open_stream(mic, lambda *_: None).close()  # each one restarts PortAudio
        finally:
            stop.set()

    playing.close()
    assert errors == []
    assert len(world.instances) > 200
    assert all(s.closed for s in world.streams)
