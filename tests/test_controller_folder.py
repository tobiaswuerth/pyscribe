"""The save folder: choosing it, locking it, and refusing a change while it is in use."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from controller_harness import running_controller
from fakes import (
    FakeClock,
    read_only_settings,
)

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.storage.instance import AlreadyRunningError, hold_folder_lock
from pyscribe.ui.control.controller import AppController


@pytest.fixture
def clock() -> FakeClock:
    """Drive the level meters' clock."""
    return FakeClock()


@pytest.fixture
def controller(tmp_path: Path, clock: FakeClock) -> Iterator[AppController]:
    with running_controller(tmp_path, clock) as running:
        yield running


def test_store_follows_the_saved_folder(controller: AppController, tmp_path: Path) -> None:
    assert controller.folder.path == tmp_path / "runs"
    assert controller.runs.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_folder_cannot_change_while_recording(controller: AppController, tmp_path: Path) -> None:
    controller.recording.start()

    with pytest.raises(InvalidTransitionError, match="Stop the recording"):
        controller.folder.change(tmp_path / "new")
    controller.recording.stop()


def test_save_folder_must_exist_and_is_stored_absolute(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="existing folder"):
        controller.folder.change(tmp_path / "typo")
    assert controller.folder.path == tmp_path / "runs"

    (tmp_path / "Aufnahmen").mkdir()
    monkeypatch.chdir(tmp_path)
    controller.folder.change(Path("Aufnahmen"))

    assert controller.folder.path == (tmp_path / "Aufnahmen").resolve()
    assert controller.runs.run_dir("2026-11-26_09-30-00").parent == controller.folder.path


def test_save_folder_that_cannot_be_saved_changes_nothing(
    controller: AppController, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "new").mkdir()

    monkeypatch.setattr(controller._s.settings_store, "save", read_only_settings)
    with pytest.raises(PermissionError):
        controller.folder.change(tmp_path / "new")

    assert controller.folder.path == tmp_path / "runs"
    assert controller.runs.run_dir("2026-11-26_09-30-00").parent == tmp_path / "runs"


def test_a_folder_another_pyscribe_uses_is_refused(
    controller: AppController, tmp_path: Path
) -> None:
    taken = tmp_path / "taken"
    taken.mkdir()
    other = hold_folder_lock(taken)

    with pytest.raises(ValueError, match="Another PyScribe already uses the folder"):
        controller.folder.change(taken)

    assert controller.folder.path == tmp_path / "runs"
    assert controller._s.settings_store.load().save_dir == tmp_path / "runs"
    other.close()


def test_the_lock_follows_the_folder(controller: AppController, tmp_path: Path) -> None:
    (tmp_path / "new").mkdir()

    controller.folder.change(tmp_path / "new")

    hold_folder_lock(tmp_path / "runs").close()  # the old folder is free for another PyScribe
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock((tmp_path / "new").resolve())


def test_folder_cannot_change_while_a_transcription_is_queued(
    controller: AppController, tmp_path: Path
) -> None:
    controller.recording.start()
    controller.recording.stop()  # queues the transcription (the queue is not running here)
    (tmp_path / "new").mkdir()

    with pytest.raises(InvalidTransitionError, match="Wait for transcriptions"):
        controller.folder.change(tmp_path / "new")

    assert controller.folder.path == tmp_path / "runs"


def test_a_refused_change_of_folder_does_not_hold_off_recording(
    controller: AppController, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="not an existing folder"):
        controller.folder.change(tmp_path / "missing")

    run_id = controller.recording.start()
    controller.recording.stop()

    assert (tmp_path / "runs" / run_id).is_dir()
