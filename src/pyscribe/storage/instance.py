"""One PyScribe per settings file and per save folder, and one worker per data folder.

A second instance would mark the first one's recording and transcriptions as interrupted when it
starts, so it must not share what the first one works on: the settings file, and above all the
folder with the recordings. The lock files are `settings.lock` next to the settings file,
`.pyscribe.lock` in the save folder and `worker.lock` in the worker's data folder. Owner: the app
or the worker, which creates the file on start and never writes to it; the operating system
releases the lock when the process ends, even after a crash, so a leftover file is harmless.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import BinaryIO, Protocol


class _Msvcrt(Protocol):
    LK_NBLCK: int

    def locking(self, fd: int, mode: int, _nbytes: int, /) -> None: ...


class _Fcntl(Protocol):
    LOCK_EX: int
    LOCK_NB: int

    def flock(self, fd: int, _operation: int, /) -> None: ...


def _lock_windows(handle: BinaryIO) -> None:
    msvcrt: _Msvcrt = import_module("msvcrt")
    handle.seek(0)
    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)


def _lock_posix(handle: BinaryIO) -> None:
    fcntl: _Fcntl = import_module("fcntl")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock(handle: BinaryIO) -> None:
    lock = _lock_windows if sys.platform == "win32" else _lock_posix
    lock(handle)


class AlreadyRunningError(RuntimeError):
    pass


FOLDER_LOCK = ".pyscribe.lock"
"""Name of the lock file in a save folder."""


def hold_lock(path: Path, *, already_running: str) -> BinaryIO:
    """Lock `path` for this process; `already_running` is the error message if another holds it.

    Keep the returned file open while the lock is needed; closing it releases the lock.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        _lock(handle)
    except OSError as error:
        handle.close()
        raise AlreadyRunningError(already_running) from error
    return handle


def hold_instance_lock(settings_path: Path) -> BinaryIO:
    """Lock the settings profile for this process."""
    message = (
        f"PyScribe is already running with the settings in {settings_path}. Switch to that "
        "window, or close it before starting PyScribe again."
    )
    return hold_lock(settings_path.with_suffix(".lock"), already_running=message)


def hold_folder_lock(save_dir: Path) -> BinaryIO:
    """Lock the folder with the recordings for this process (also for another settings file)."""
    message = (
        f"Another PyScribe already uses the folder {save_dir}. Close it, or choose another folder."
    )
    return hold_lock(save_dir / FOLDER_LOCK, already_running=message)


class FolderLock:
    """The lock of the save folder this process records into, which follows a change of folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._handle = hold_folder_lock(folder)

    @contextmanager
    def moving(self, folder: Path) -> Iterator[None]:
        """Lock `folder` for the change made in the block, then free the old folder.

        Raises AlreadyRunningError, before the block runs, if another PyScribe uses `folder`. If
        the block fails, the new folder is freed and the old one stays locked.
        """
        if folder == self.folder:
            yield
            return
        handle = hold_folder_lock(folder)
        try:
            yield
        except BaseException:
            handle.close()
            raise
        self._handle.close()
        self._handle, self.folder = handle, folder

    def close(self) -> None:
        self._handle.close()
