from datetime import UTC, datetime
from pathlib import Path
from typing import override

import pytest
from fakes import make_old

from pyscribe.domain.runs import RecordingState, RunInfo
from pyscribe.storage import atomic
from pyscribe.storage.atomic import sweep_stale_temps, write_text_atomic
from pyscribe.storage.runs import RunFolders, RunStore

CREATED = datetime(2026, 11, 26, 9, 30, 0, tzinfo=UTC)
STALE_TEMP = ".recording.json.ab12cd34.tmp"


def test_a_locked_file_is_waited_for_between_attempts_for_about_half_a_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    target = tmp_path / "transcription.json"
    write_text_atomic(target, "old")
    attempts: list[Path] = []

    def replace(self: Path, destination: Path) -> Path:
        del destination
        attempts.append(self)
        msg = "locked"
        raise PermissionError(msg)

    monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(PermissionError):
        write_text_atomic(target, "new", sleep=sleeps.append)

    assert len(sleeps) == len(attempts) - 1
    assert all(s == atomic.REPLACE_DELAY_S > 0 for s in sleeps)
    assert 0.4 <= sum(sleeps) <= 0.6


def test_only_temp_files_of_this_store_are_swept(tmp_path: Path) -> None:
    ours = tmp_path / STALE_TEMP
    others = [tmp_path / name for name in (".keep.tmp", "01-mic.flac", ".recording.json.tmp")]
    for path in (ours, *others):
        path.write_text("x", encoding="utf-8")
        make_old(path)

    sweep_stale_temps(tmp_path)

    assert not ours.exists()
    assert all(path.exists() for path in others)


def test_folders_lists_run_folders_only(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)
    (tmp_path / "notes").mkdir()
    (tmp_path / ".deleting-gone").mkdir()
    (tmp_path / "2026-11-26_09-30-01").write_text("a file, not a run", encoding="utf-8")

    assert store.folders.ids() == [run_id]


def test_deleted_runs_are_swept_once_per_store_and_folder(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.listing.runs()
    late = tmp_path / ".deleting-late"
    late.mkdir()

    store.listing.runs()

    assert late.exists()
    RunStore(tmp_path).listing.runs()
    assert not late.exists()


def test_temp_files_of_a_run_are_swept_once_per_store(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, folder = store.folders.create(CREATED)
    store.save_notes(run_id, store.load_notes(run_id))
    late = folder / STALE_TEMP
    late.write_text("{", encoding="utf-8")
    make_old(late)

    store.save_notes(run_id, store.load_notes(run_id))

    assert late.exists()
    RunStore(tmp_path).save_notes(run_id, store.load_notes(run_id))
    assert not late.exists()


class DeletingFolders(RunFolders):
    def __init__(self, root: Path, victim: str) -> None:
        super().__init__(root)
        self._victim = victim

    @override
    def sweep(self, run_dir: Path) -> None:
        if run_dir.name == self._victim:
            self.delete(self._victim)
        super().sweep(run_dir)


def _saved(store: RunStore, created: datetime) -> str:
    run_id, _ = store.folders.create(created)
    info = RunInfo(
        id=run_id, created=created, duration_s=1.0, state=RecordingState.COMPLETE, tracks=()
    )
    store.save_info(info)
    return run_id


class _StoreLosingOne(RunStore):
    """The store of another window, which deletes one recording while this one lists them."""

    def __init__(self, root: Path, victim: str) -> None:
        super().__init__(root)
        self.folders = DeletingFolders(root, victim)


def test_a_recording_deleted_while_the_list_is_read_is_left_out_of_it(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    kept = _saved(store, CREATED)
    gone = _saved(store, CREATED.replace(second=1))

    assert [entry.id for entry in _StoreLosingOne(tmp_path, gone).listing.runs()] == [kept]


def test_sweeping_a_folder_that_is_gone_does_nothing(tmp_path: Path) -> None:
    sweep_stale_temps(tmp_path / "gone")
