import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import suppress
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from controller_harness import fakes_of, recorded_run, running_controller, transcribed_run
from fakes import FakeClock
from hang_guards import joined, threads_end, wait_until
from wave_harness import SHAPE, CountingReader, playback_with, sounding_run, wave_file

from pyscribe.engine.audio_io import AudioDecodeError, HaltedError
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.playback import Playback, Shape


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_the_wave_is_ready_once_a_recording_stops_or_a_file_is_added(
    controller: AppController, clock: FakeClock, tmp_path: Path
) -> None:
    controller.playback.start()
    try:
        recorded = sounding_run(controller, clock)
        source = tmp_path / "talk.flac"
        source.write_bytes(controller._s.store.audio.paths(recorded)[0].read_bytes())
        added = controller.actions.import_file(source).info.id
        for run_id in (recorded, added):
            wait_until(wave_file(controller, run_id).exists, what=f"the wave of {run_id}")
    finally:
        controller.playback.stop()

    reader = CountingReader()
    for run_id in (recorded, added):
        shape = playback_with(controller, reader).envelope(run_id)
        assert len(shape) == pytest.approx(100, abs=3)
        assert float(np.median(shape)) == pytest.approx(0.5, abs=0.05)
    assert reader.read == []


def test_a_recording_whose_wave_cannot_be_prepared_holds_up_no_other(
    controller: AppController, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    deleted, silent = transcribed_run(controller), recorded_run(controller)
    controller.actions.delete_audio(deleted)
    kept = sounding_run(controller, clock)
    playback = Playback(lambda: controller._s.store)
    for run_id in (deleted, "2026-01-01_00-00-00", silent, kept):
        playback.soon(run_id)

    playback.start()
    try:
        wait_until(wave_file(controller, kept).exists, what="the wave that can be prepared")
    finally:
        playback.stop()

    assert not any(record.exc_info for record in caplog.records)
    assert not wave_file(controller, deleted).exists()


def test_audio_that_cannot_be_decoded_leaves_no_wave_and_is_tried_when_opened(
    controller: AppController,
) -> None:
    run_id = recorded_run(controller)
    reader = CountingReader()
    reader.error = AudioDecodeError("damaged")
    playback = playback_with(controller, reader)
    playback.soon(run_id)
    playback.start()
    try:
        wait_until(lambda: reader.read == [run_id], what="the audio to be read")
    finally:
        playback.stop()

    with pytest.raises(AudioDecodeError):
        playback.envelope(run_id)
    assert reader.read == [run_id, run_id]
    assert not wave_file(controller, run_id).exists()


def test_closing_the_app_gives_up_the_wave_being_read(
    controller: AppController, caplog: pytest.LogCaptureFixture
) -> None:
    first, second = recorded_run(controller), recorded_run(controller)
    asked: list[str] = []
    given_up: list[str] = []

    def reads_until_halted(
        paths: Sequence[Path], *, halted: Callable[[], bool]
    ) -> npt.NDArray[np.float32]:
        asked.append(paths[0].parent.name)
        wait_until(halted, what="PyScribe to close")
        given_up.append(paths[0].parent.name)
        raise HaltedError

    playback = Playback(lambda: controller._s.store, read_shape=reads_until_halted)
    for run_id in (first, second):
        playback.soon(run_id)
    playback.start()
    wait_until(lambda: asked == [first], what="the first wave to be read")

    playback.stop()

    assert (asked, given_up) == ([first], [first])
    assert not wave_file(controller, first).exists()
    assert not any(record.exc_info for record in caplog.records)


@pytest.mark.parametrize("asks", ["background", "window"])
def test_deleting_a_recording_does_not_wait_for_its_wave(
    controller: AppController, caplog: pytest.LogCaptureFixture, asks: str
) -> None:
    deleted, other = recorded_run(controller), recorded_run(controller)
    asked: list[str] = []
    refused: list[str] = []

    def reads_until_halted(
        paths: Sequence[Path], *, halted: Callable[[], bool]
    ) -> npt.NDArray[np.float32]:
        asked.append(paths[0].parent.name)
        if asked == [deleted]:
            wait_until(halted, what="the deletion to stop the reading")
            raise HaltedError
        return SHAPE

    def window() -> None:
        with pytest.raises(FileNotFoundError, match="is being deleted") as error:
            playback.envelope(deleted)
        refused.append(str(error.value))

    playback = Playback(lambda: controller._s.store, read_shape=reads_until_halted)
    if asks == "background":
        playback.soon(deleted)
    playback.soon(other)
    with threads_end():
        if asks == "window":
            threading.Thread(target=window).start()
            wait_until(lambda: asked == [deleted], what="the window to read the wave")
        playback.start()
        try:
            wait_until(lambda: bool(asked), what="the wave to be read")
            controller.actions.delete_run(deleted)
            wait_until(wave_file(controller, other).exists, what="the wave of the other one")
        finally:
            playback.stop()

    assert asked == [deleted, other]
    assert len(refused) == (asks == "window")
    assert not controller._s.store.folders.run_dir(deleted).exists()
    assert not any(record.exc_info for record in caplog.records)


class _HoldsTheFirst:
    """Decodes the first recording asked of it until released or halted, the others at once."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.release = threading.Event()
        self.given_up: list[str] = []

    def __call__(
        self, paths: Sequence[Path], *, halted: Callable[[], bool]
    ) -> npt.NDArray[np.float32]:
        self.asked.append(paths[0].parent.name)
        if len(self.asked) == 1:
            wait_until(lambda: self.release.is_set() or halted(), what="the decoding to end")
        if halted():
            self.given_up.append(paths[0].parent.name)
            raise HaltedError
        return SHAPE


@pytest.fixture
def held(controller: AppController) -> Iterator[tuple[Playback, _HoldsTheFirst, str]]:
    first = recorded_run(controller)
    reader = _HoldsTheFirst()
    playback = Playback(lambda: controller._s.store, read_shape=reader)

    def window() -> None:
        with suppress(FileNotFoundError):
            playback.envelope(first)

    with threads_end():
        threading.Thread(target=window).start()
        try:
            wait_until(lambda: reader.asked == [first], what="the window to read a long recording")
            yield playback, reader, first
        finally:
            reader.release.set()
            playback.stop()


def _looked_for(controller: AppController, run_id: str) -> int:
    return fakes_of(controller).store.switches.read.count((run_id, "waveform.json"))


def test_a_recording_waiting_for_its_turn_can_be_deleted(
    controller: AppController, held: tuple[Playback, _HoldsTheFirst, str]
) -> None:
    playback, reader, first = held
    waiting = recorded_run(controller)
    playback.soon(waiting)
    playback.start()
    wait_until(lambda: _looked_for(controller, waiting) == 1, what="its turn to be waited for")

    controller.actions.delete_run(waiting)

    assert reader.asked == [first]
    assert not controller._s.store.folders.run_dir(waiting).exists()


def test_a_kept_wave_is_shown_while_another_recording_is_decoded(
    controller: AppController, held: tuple[Playback, _HoldsTheFirst, str]
) -> None:
    playback, reader, first = held
    known = recorded_run(controller)
    playback_with(controller, CountingReader()).envelope(known)

    shape = playback.envelope(known)

    assert shape == pytest.approx(SHAPE, abs=0.001)
    assert reader.asked == [first]


def test_two_who_ask_for_one_wave_at_once_share_its_decoding(
    controller: AppController, held: tuple[Playback, _HoldsTheFirst, str]
) -> None:
    playback, reader, first = held
    shown: list[Shape] = []
    second = threading.Thread(target=lambda: shown.append(playback.envelope(first)))
    before = _looked_for(controller, first)
    second.start()
    wait_until(lambda: _looked_for(controller, first) > before, what="the second to ask")

    reader.release.set()
    joined(second)

    assert shown[0] == pytest.approx(SHAPE, abs=0.001)
    assert reader.asked == [first]


def test_closing_ends_the_reading_of_the_window_too(
    controller: AppController, held: tuple[Playback, _HoldsTheFirst, str]
) -> None:
    playback, reader, first = held
    waiting = recorded_run(controller)
    playback.soon(waiting)
    playback.start()

    playback.stop()

    assert reader.given_up[0] == first
    assert reader.asked == reader.given_up
    assert not wave_file(controller, first).exists()
    assert not wave_file(controller, waiting).exists()


def test_an_unexpected_failure_costs_only_its_own_recording(
    controller: AppController, caplog: pytest.LogCaptureFixture
) -> None:
    broken = [recorded_run(controller), recorded_run(controller)]
    fine = recorded_run(controller)

    def fails_twice(
        paths: Sequence[Path], *, halted: Callable[[], bool]
    ) -> npt.NDArray[np.float32]:
        del halted
        if paths[0].parent.name in broken:
            raise MemoryError
        return SHAPE

    playback = Playback(lambda: controller._s.store, read_shape=fails_twice)
    for run_id in (*broken, fine):
        playback.soon(run_id)
    playback.start()
    try:
        wait_until(wave_file(controller, fine).exists, what="the wave after the failure")
    finally:
        playback.stop()

    assert "MemoryError" in caplog.text
