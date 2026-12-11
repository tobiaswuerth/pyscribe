import threading
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import soundfile as sf
from controller_harness import fakes_of, rebuilt, running_controller, transcribed_run
from fake_core import ResumingRunner, ScriptedJob, stored_run
from fake_services import Hold
from fakes import FakeBackend, FakeClock, frequent_thread_switches
from hang_guards import WAIT_S, threads_end

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.runs import RecordingState
from pyscribe.domain.summaries import SummaryChoice
from pyscribe.storage.runs import RunStore
from pyscribe.summary.prompt import Notes
from pyscribe.ui.control.controller import AppController

if TYPE_CHECKING:
    from pyscribe.ui.control.views import Saved

NOW = datetime(2026, 12, 11, 15, tzinfo=UTC)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


class _SwitchingFolder:
    controller: AppController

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
    controller: AppController, tmp_path: Path
) -> None:
    source = tmp_path / "Vortrag.flac"
    sf.write(source, np.zeros(1600, dtype=np.float32), 16_000, format="FLAC")
    (tmp_path / "new").mkdir()
    controller.transcription.set_auto_transcribe(enabled=False)
    refusals: list[str] = []

    def switching() -> None:
        try:
            controller.folder.change(tmp_path / "new")
        except InvalidTransitionError as error:
            refusals.append(str(error))

    fakes_of(controller).store.switches.before_create = switching

    controller.actions.import_file(source)

    assert len(refusals) == 1
    assert controller.folder.path == tmp_path / "runs"
    controller.folder.change(tmp_path / "new")


def _folder_change_held(
    controller: AppController, target: Path
) -> tuple[threading.Thread, threading.Event]:
    hold = Hold()
    fakes_of(controller).folder_lock.before_moving = hold.block
    changer = threading.Thread(target=controller.folder.change, args=(target,))
    changer.start()
    assert hold.started.wait(WAIT_S)
    return changer, hold.release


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
    controller: AppController, tmp_path: Path, work: str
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
    changer, release = _folder_change_held(controller, tmp_path / "new")
    try:
        with pytest.raises(InvalidTransitionError, match="folder is being changed"):
            starts[work]()
    finally:
        release.set()
        changer.join(WAIT_S)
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
    rounds = threading.Barrier(2)

    def switch() -> None:
        try:
            for turn in range(50):
                rounds.wait(WAIT_S)
                with suppress(InvalidTransitionError):
                    controller.folder.change(folders[turn % 2])  # as the recording stops
                rounds.wait(WAIT_S)
                with suppress(InvalidTransitionError):
                    controller.folder.change(folders[(turn + 1) % 2])  # as the next one starts
                rounds.wait(WAIT_S)
        except BaseException:
            rounds.abort()  # the recorder would wait for this thread
            raise

    def record() -> None:
        try:
            for _ in range(50):
                recorded.append(controller.recording.start())
                rounds.wait(WAIT_S)
                controller.recording.stop()
                rounds.wait(WAIT_S)
                with suppress(InvalidTransitionError):
                    recorded.append(controller.recording.start())
                    controller.recording.stop()
                rounds.wait(WAIT_S)
        except BaseException:
            rounds.abort()
            raise

    with frequent_thread_switches(), threads_end():
        switcher = threading.Thread(target=switch)
        switcher.start()
        record()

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
    (tmp_path / "new").mkdir()
    backend = cast("FakeBackend", controller._s.backend)
    backend.slow_open = release = threading.Event()
    starter = threading.Thread(target=controller.recording.start)
    starter.start()
    try:
        assert backend.opening.wait(WAIT_S)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        starter.join(WAIT_S)
        assert not starter.is_alive()

    assert controller.folder.path == tmp_path / "runs"
    controller.recording.stop()


def test_the_folder_cannot_change_between_stopping_a_recording_and_queueing_it(
    controller: AppController, tmp_path: Path
) -> None:
    controller.transcription.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    controller.recording.start()
    hold = Hold()
    stopped, release = hold.started, hold.release
    fakes_of(controller).recorder.after_stop = hold.block
    saved: list[Saved] = []
    stopper = threading.Thread(target=lambda: saved.append(controller.recording.stop()))
    stopper.start()
    try:
        assert stopped.wait(WAIT_S)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        stopper.join(WAIT_S)
        assert not stopper.is_alive()

    assert [s.problem for s in saved] == [None]
    assert controller.folder.path == tmp_path / "runs"


def test_the_folder_cannot_change_while_a_transcription_is_being_queued(
    controller: AppController, tmp_path: Path
) -> None:
    run_id = transcribed_run(controller)
    controller.transcription.set_diarize(enabled=False)
    (tmp_path / "new").mkdir()
    hold = Hold()
    saving, release = hold.started, hold.release
    fakes_of(controller).store.switches.before_save_status = hold.block
    queuer = threading.Thread(target=controller.actions.transcribe, args=(run_id,))
    queuer.start()
    try:
        assert saving.wait(WAIT_S)
        with pytest.raises(InvalidTransitionError, match="Wait for"):
            controller.folder.change(tmp_path / "new")
    finally:
        release.set()
        queuer.join(WAIT_S)
        assert not queuer.is_alive()

    assert controller.folder.path == tmp_path / "runs"


def test_jobs_left_on_the_worker_in_the_new_folder_are_queued_to_be_followed_again(
    tmp_path: Path,
) -> None:
    reference = "http://worker.example/v1/jobs/run-7"
    store, run_id = stored_run(tmp_path / "other", NOW)
    store.save_status(
        run_id, JobStatus(state=JobState.FAILED, started_at=NOW, remote_job=reference)
    )
    runner = ResumingRunner(ScriptedJob(reference=reference))

    with running_controller(tmp_path, FakeClock()) as base:
        controller = rebuilt(replace(base._s, worker_runner=lambda _settings: runner))
        controller.folder.change(tmp_path / "other")
        status = controller._s.jobs.watch.status(run_id)

    assert status is not None
    assert status.state is JobState.QUEUED
    assert status.remote_job == reference
