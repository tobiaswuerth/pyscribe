"""The save folder changing while other work runs: nothing starts, ends or splits across folders."""

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import soundfile as sf
from controller_harness import rebuilt, running_controller, transcribed_run
from fakes import (
    FakeBackend,
    FakeClock,
    frequent_thread_switches,
    threads_end,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobStatus
from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.storage.runs import RunStore
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController

if TYPE_CHECKING:
    from pyscribe.ui.control.views import Saved


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


class _SwitchingFolder:
    """A summarizer that finds the user changing the folder while Claude writes."""

    controller: AppController
    """The controller built on this summarizer."""

    def __init__(self, target: Path) -> None:
        self.target = target
        self.refusal = ""

    def summarize(self, transcript: str, choice: SummaryChoice, *, language: str) -> Notes:
        del transcript, choice, language
        try:
            self.controller.folder.change(self.target)
        except InvalidTransitionError as error:
            self.refusal = str(error)
        return Notes("T", "M")


def test_the_folder_cannot_change_while_a_summary_is_written(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = transcribed_run(controller)
    (tmp_path / "new").mkdir()
    summarizer = _SwitchingFolder(tmp_path / "new")
    controller = summarizer.controller = rebuilt(replace(controller._s, summarizer=summarizer))

    controller.summaries.summarize(run_id)

    assert "summary or the import" in summarizer.refusal
    assert controller.folder.path == tmp_path / "runs"
    assert controller.runs.views()[0].notes.summary is not None


def test_the_folder_cannot_change_while_a_file_is_imported(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    (tmp_path / "new").mkdir()
    controller.transcription.set_auto_transcribe(enabled=False)
    refusals: list[str] = []
    real = controller._s.store.folders.create

    def switching(created: datetime) -> tuple[str, Path]:
        try:
            controller.folder.change(tmp_path / "new")
        except InvalidTransitionError as error:
            refusals.append(str(error))
        return real(created)

    monkeypatch.setattr(controller._s.store.folders, "create", switching)

    controller.actions.import_file(source)

    assert len(refusals) == 1
    assert controller.folder.path == tmp_path / "runs"
    controller.folder.change(tmp_path / "new")  # the import is over


def _folder_change_held(
    controller: AppController, target: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[threading.Thread, threading.Event]:
    """Start changing the folder to `target`; it stops after its checks until the event is set."""
    moving, release = threading.Event(), threading.Event()
    real = controller._s.folder_lock.moving

    @contextmanager
    def held(folder: Path) -> Iterator[None]:
        moving.set()
        assert release.wait(10), "the test never let the change finish"
        with real(folder):
            yield

    monkeypatch.setattr(controller._s.folder_lock, "moving", held)
    changer = threading.Thread(target=controller.folder.change, args=(target,))
    changer.start()
    assert moving.wait(10)
    return changer, release


@pytest.mark.parametrize(
    "work",
    [
        "record",
        "transcribe",
        "summarize",
        "import",
        "title",
        "delete audio",
        "delete",
        "archive",
        "change folder",
    ],
)
def test_no_work_on_the_recordings_starts_while_the_folder_changes(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, work: str
) -> None:
    """It would land in the old folder, or look for its recording in the new one."""
    run_id = transcribed_run(controller)
    controller.transcription.set_diarize(enabled=False)
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    (tmp_path / "new").mkdir()
    (tmp_path / "other").mkdir()
    starts: dict[str, Callable[[], object]] = {
        "record": controller.recording.start,
        "transcribe": lambda: controller.actions.transcribe(run_id),
        "summarize": lambda: controller.summaries.summarize(run_id),
        "import": lambda: controller.actions.import_file(source),
        "title": lambda: controller.actions.set_title(run_id, "Planung"),
        "delete audio": lambda: controller.actions.delete_audio(run_id),
        "delete": lambda: controller.actions.delete_run(run_id),
        "archive": lambda: controller.several.set_archived([run_id], archived=True),
        "change folder": lambda: controller.folder.change(tmp_path / "other"),
    }
    changer, release = _folder_change_held(controller, tmp_path / "new", monkeypatch)
    try:
        with pytest.raises(InvalidTransitionError, match="folder is being changed"):
            starts[work]()
    finally:
        release.set()
        changer.join(10)
        assert not changer.is_alive()

    assert controller.folder.path == (tmp_path / "new").resolve()


def test_recordings_started_while_the_folder_keeps_changing_each_end_whole_in_one_folder(
    controller: AppController, tmp_path: Path
) -> None:
    folders = [tmp_path / "a", tmp_path / "b"]
    for folder in folders:
        folder.mkdir()
    controller.transcription.set_auto_transcribe(enabled=False)
    recorded: list[str] = []
    stop = threading.Event()

    def switch() -> None:
        turn = 0
        while not stop.wait(0.002):  # a person changes the folder now and then, not nonstop
            with suppress(InvalidTransitionError):  # refused while something works: expected
                controller.folder.change(folders[turn % 2])
            turn += 1

    def record() -> None:
        for _ in range(100):
            with suppress(InvalidTransitionError):  # refused while the folder changes
                recorded.append(controller.recording.start())
                controller.recording.stop()

    with frequent_thread_switches(), threads_end():
        switcher = threading.Thread(target=switch)
        switcher.start()
        try:
            record()
        finally:
            stop.set()  # also when a recording failed: the switcher would run on forever

    # Every recording starts at the same fake time, so two folders can hold the same id.
    found = [e for root in [tmp_path / "runs", *folders] for e in RunStore(root).listing.runs()]
    assert recorded
    assert sorted(e.id for e in found) == sorted(recorded)
    assert all(e.info is not None and e.info.state is RecordingState.COMPLETE for e in found)


def test_a_recording_goes_into_the_new_folder_once_it_changed(
    controller: AppController, tmp_path: Path
) -> None:
    (tmp_path / "new").mkdir()
    controller.folder.change(tmp_path / "new")

    run_id = controller.recording.start()
    controller.recording.stop()

    assert (controller.folder.path / run_id).is_dir()
    assert controller.folder.path == (tmp_path / "new").resolve()


def test_the_folder_cannot_change_while_a_recording_opens_its_devices(
    controller: AppController, tmp_path: Path
) -> None:
    """The recording's folder is made before the recorder reports that it records."""
    (tmp_path / "new").mkdir()
    backend = cast("FakeBackend", controller._s.backend)
    backend.slow_open = release = threading.Event()
    starter = threading.Thread(target=controller.recording.start)
    starter.start()
    try:
        assert backend.opening.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        starter.join(10)
        assert not starter.is_alive()

    assert controller.folder.path == tmp_path / "runs"
    controller.recording.stop()


def test_the_folder_cannot_change_between_stopping_a_recording_and_queueing_it(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The recorder is idle once it stopped, but its run is still to be transcribed."""
    controller.transcription.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    controller.recording.start()
    stopped, release = threading.Event(), threading.Event()
    real = controller._s.recorder.stop

    def slow() -> RunInfo:
        info = real()
        stopped.set()
        assert release.wait(10), "the test never let the stop finish"
        return info

    monkeypatch.setattr(controller._s.recorder, "stop", slow)
    saved: list[Saved] = []
    stopper = threading.Thread(target=lambda: saved.append(controller.recording.stop()))
    stopper.start()
    try:
        assert stopped.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        stopper.join(10)
        assert not stopper.is_alive()

    assert [s.problem for s in saved] == [None]
    assert controller.folder.path == tmp_path / "runs"


def test_the_folder_cannot_change_while_a_transcription_is_being_queued(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The queue counts the job only once its first status is written."""
    run_id = transcribed_run(controller)
    controller.transcription.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    saving, release = threading.Event(), threading.Event()
    real = controller._s.store.save_status

    def slow(run: str, status: JobStatus) -> None:
        saving.set()
        assert release.wait(10), "the test never let the write finish"
        real(run, status)

    monkeypatch.setattr(controller._s.store, "save_status", slow)
    queuer = threading.Thread(target=controller.actions.transcribe, args=(run_id,))
    queuer.start()
    try:
        assert saving.wait(10)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        queuer.join(10)
        assert not queuer.is_alive()

    assert controller.folder.path == tmp_path / "runs"
