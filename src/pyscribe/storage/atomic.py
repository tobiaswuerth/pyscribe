import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path

REPLACE_ATTEMPTS = 10
REPLACE_DELAY_S = 0.05
"""On Windows replacing a file fails while another process (a virus scanner, a player) has it open;
that lasts moments, so the replacement is retried for about half a second."""
STALE_TEMP_S = 3600.0
_TEMP_NAME = re.compile(r"\..+\.[a-z0-9_]{8}\.tmp")
"""What `tempfile.mkstemp` makes of the prefix and suffix used below."""
logger = logging.getLogger(__name__)


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text so readers see either the old or the new file, never a partial one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    _sync_folder(path.parent)


def _fsync_folder(folder: Path) -> None:
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _journal_commits_the_rename(folder: Path) -> None:
    """Do nothing: Windows cannot open a folder to sync it, and its journal commits the rename."""
    del folder


def _sync_folder(folder: Path) -> None:
    """Make the rename itself durable: without it a power loss can bring the old file back."""
    sync = _journal_commits_the_rename if sys.platform == "win32" else _fsync_folder
    sync(folder)


def _replace(tmp: Path, path: Path) -> None:
    for _ in range(REPLACE_ATTEMPTS - 1):
        try:
            tmp.replace(path)
        except PermissionError:
            time.sleep(REPLACE_DELAY_S)
        else:
            return
    tmp.replace(path)


def sweep_stale_temps(folder: Path) -> None:
    """Delete temp files that a killed process left in `folder`.

    Only old ones go, so a write in progress in another process is never touched.
    """
    oldest_kept = time.time() - STALE_TEMP_S
    for entry in folder.iterdir():
        if not _TEMP_NAME.fullmatch(entry.name):
            continue
        try:
            if entry.stat().st_mtime < oldest_kept:
                entry.unlink()
        except OSError:
            logger.warning("Cannot remove the stale temp file %s", entry, exc_info=True)
