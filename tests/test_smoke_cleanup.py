import stat
from pathlib import Path

from smoke import removal_failure


def test_the_smoke_folder_is_removed(tmp_path: Path) -> None:
    root = tmp_path / "smoke"
    (root / "runs").mkdir(parents=True)

    assert removal_failure(root) is None
    assert not root.exists()


def test_a_smoke_folder_that_cannot_be_removed_says_why(tmp_path: Path) -> None:
    root = tmp_path / "smoke"
    locked = root / "locked"
    locked.mkdir(parents=True)
    (locked / "kept").write_text("x")
    (locked / "kept").chmod(stat.S_IREAD)
    locked.chmod(stat.S_IREAD | stat.S_IEXEC)

    problem = removal_failure(root)

    locked.chmod(0o700)
    (locked / "kept").chmod(0o600)
    assert problem is not None
    assert problem.startswith(f"could not remove {root}: ")
