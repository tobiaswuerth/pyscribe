import errno
import os
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from pyscribe.storage.instance import (
    FOLDER_LOCK,
    AlreadyRunningError,
    FolderLock,
    hold_folder_lock,
    hold_instance_lock,
    hold_lock,
)


def test_a_second_instance_with_the_same_settings_is_refused(tmp_path: Path) -> None:
    settings = tmp_path / "PyScribe" / "settings.json"

    first = hold_instance_lock(settings)
    with pytest.raises(AlreadyRunningError, match="already running"):
        hold_instance_lock(settings)
    other_profile = hold_instance_lock(tmp_path / "other.json")

    first.close()  # the first instance exits (the OS also releases the lock if it crashes)
    hold_instance_lock(settings).close()
    other_profile.close()


def test_the_message_for_a_refused_lock_can_be_given_by_the_caller(tmp_path: Path) -> None:
    held = hold_lock(tmp_path / "worker.lock", already_running="unused")

    with pytest.raises(AlreadyRunningError) as refused:
        hold_lock(tmp_path / "worker.lock", already_running="Another worker is here.")

    assert str(refused.value) == "Another worker is here."
    held.close()


class _FakeLockModule(ModuleType):
    def __init__(self, name: str, *, refuse: int | None = None) -> None:
        super().__init__(name)
        self.refuse = refuse
        self.calls: list[tuple[int, ...]] = []
        self.LK_NBLCK = 7
        self.LOCK_EX = 2
        self.LOCK_NB = 4

    def locking(self, fd: int, mode: int, nbytes: int) -> None:
        self.calls.append((fd, mode, nbytes))
        self._answer()

    def flock(self, fd: int, operation: int) -> None:
        self.calls.append((fd, operation))
        self._answer()

    def _answer(self) -> None:
        if self.refuse is not None:
            raise OSError(self.refuse, os.strerror(self.refuse))


def _install(monkeypatch: pytest.MonkeyPatch, platform: str, module: _FakeLockModule) -> None:
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(sys, "platform", platform)


def test_windows_locks_the_first_byte_without_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    msvcrt = _FakeLockModule("msvcrt")
    fcntl = _FakeLockModule("fcntl")
    monkeypatch.setitem(sys.modules, "fcntl", fcntl)
    _install(monkeypatch, "win32", msvcrt)

    handle = hold_instance_lock(tmp_path / "settings.json")
    descriptor = handle.fileno()
    handle.close()

    assert msvcrt.calls == [(descriptor, 7, 1)]
    assert fcntl.calls == []


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_take_an_exclusive_lock_without_waiting(
    platform: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fcntl = _FakeLockModule("fcntl")
    msvcrt = _FakeLockModule("msvcrt")
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    _install(monkeypatch, platform, fcntl)

    handle = hold_instance_lock(tmp_path / "settings.json")
    descriptor = handle.fileno()
    handle.close()

    assert fcntl.calls == [(descriptor, 2 | 4)]
    assert msvcrt.calls == []


@pytest.mark.parametrize(
    ("platform", "name", "refusal"),
    [("win32", "msvcrt", errno.EACCES), ("linux", "fcntl", errno.EWOULDBLOCK)],
)
def test_a_refused_lock_means_another_instance_and_frees_the_file(
    platform: str, name: str, refusal: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _FakeLockModule(name, refuse=refusal)
    _install(monkeypatch, platform, module)
    settings = tmp_path / "settings.json"

    with pytest.raises(AlreadyRunningError, match=r"already running with the settings in .*Switch"):
        hold_instance_lock(settings)

    # Windows refuses to delete a file that is still open
    settings.with_suffix(".lock").unlink()


def test_a_second_instance_on_the_same_save_folder_is_refused_whatever_its_settings(
    tmp_path: Path,
) -> None:
    save_dir = tmp_path / "Recordings"
    hold_instance_lock(tmp_path / "a.json").close()

    first = hold_folder_lock(save_dir)
    with pytest.raises(AlreadyRunningError, match=r"Another PyScribe already uses the folder .*"):
        hold_folder_lock(save_dir)
    other_folder = hold_folder_lock(tmp_path / "Elsewhere")

    first.close()
    hold_folder_lock(save_dir).close()
    other_folder.close()
    assert (save_dir / FOLDER_LOCK).exists()
    assert FOLDER_LOCK.startswith(".")  # not a run, and out of the way in the folder


def test_the_folder_lock_moves_to_a_new_folder_and_frees_the_old_one(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    lock = FolderLock(first)

    with lock.moving(second):
        pass

    assert lock.folder == second
    hold_folder_lock(first).close()
    with pytest.raises(AlreadyRunningError, match="Another PyScribe"):
        hold_folder_lock(second)
    lock.close()


def test_a_folder_another_pyscribe_uses_is_refused_and_the_old_lock_kept(tmp_path: Path) -> None:
    first, taken = tmp_path / "first", tmp_path / "taken"
    lock, other = FolderLock(first), hold_folder_lock(taken)

    with pytest.raises(AlreadyRunningError, match=f"uses the folder {re.escape(str(taken))}"):
        lock.moving(taken).__enter__()

    assert lock.folder == first
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock(first)
    other.close()
    lock.close()


def test_a_failed_change_inside_the_move_keeps_the_old_lock(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    lock = FolderLock(first)

    full = "disk full"
    with pytest.raises(OSError, match=full), lock.moving(second):
        raise OSError(full)

    assert lock.folder == first
    hold_folder_lock(second).close()
    with pytest.raises(AlreadyRunningError):
        hold_folder_lock(first)
    lock.close()


@pytest.mark.parametrize("spelled", ["runs", "runs/../runs"], ids=["same", "another spelling"])
def test_moving_to_the_folder_already_locked_keeps_its_lock(tmp_path: Path, spelled: str) -> None:
    folder = tmp_path / "runs"
    folder.mkdir()
    lock = FolderLock(tmp_path / spelled)

    with lock.moving(folder):
        pass

    with pytest.raises(AlreadyRunningError):
        hold_folder_lock(folder)
    lock.close()
    hold_folder_lock(folder).close()


@pytest.mark.parametrize(("platform", "name"), [("win32", "msvcrt"), ("linux", "fcntl")])
def test_a_lock_that_fails_otherwise_names_the_file_and_not_another_instance(
    platform: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, platform, _FakeLockModule(name, refuse=errno.ENOLCK))
    settings = tmp_path / "settings.json"

    with pytest.raises(OSError, match=re.escape(f"Cannot lock {settings.with_suffix('.lock')}")):
        hold_instance_lock(settings)

    settings.with_suffix(".lock").unlink()
