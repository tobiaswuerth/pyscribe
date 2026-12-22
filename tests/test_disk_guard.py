import os
from pathlib import Path

import pytest
from disk_guard import FLUSH, without_the_disk


def test_a_flush_in_a_test_does_not_wait_for_the_disk(tmp_path: Path) -> None:
    assert os.fsync is without_the_disk
    with (tmp_path / "written").open("wb") as file:
        os.fsync(file)
        os.fsync(file.fileno())


def test_flushing_what_is_not_open_fails_as_on_the_disk(tmp_path: Path) -> None:
    never_opened = 987_654
    with (tmp_path / "closed").open("wb") as closed:
        pass

    for flush in (FLUSH, without_the_disk):
        with pytest.raises(OSError, match=r"Bad file descriptor|handle is invalid"):
            flush(never_opened)
        with pytest.raises(ValueError, match="closed file"):
            flush(closed)
