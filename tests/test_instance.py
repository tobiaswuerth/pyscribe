import sys
from pathlib import Path
from types import ModuleType

import pytest

from pyscribe.storage.instance import AlreadyRunningError, hold_instance_lock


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
    held = hold_instance_lock(tmp_path / "worker.json")

    with pytest.raises(AlreadyRunningError) as refused:
        hold_instance_lock(tmp_path / "worker.json", already_running="Another worker is here.")

    assert str(refused.value) == "Another worker is here."
    held.close()


class _FakeLockModule(ModuleType):
    """Stands in for msvcrt or fcntl, which exist on one family of operating systems only."""

    def __init__(self, name: str, *, refuse: bool = False) -> None:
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
        if self.refuse:
            msg = "locked by another process"
            raise OSError(msg)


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


@pytest.mark.parametrize(("platform", "name"), [("win32", "msvcrt"), ("linux", "fcntl")])
def test_a_refused_lock_means_another_instance_and_frees_the_file(
    platform: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _FakeLockModule(name, refuse=True)
    _install(monkeypatch, platform, module)
    settings = tmp_path / "settings.json"

    with pytest.raises(AlreadyRunningError, match=r"already running with the settings in .*Switch"):
        hold_instance_lock(settings)

    # Windows refuses to delete a file that is still open
    settings.with_suffix(".lock").unlink()
