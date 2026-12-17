from pathlib import Path

TESTS = Path(__file__).parent
CONFTEST = (TESTS / "conftest.py").read_text(encoding="utf-8")
HANG_GUARDS = (TESTS / "hang_guards.py").read_text(encoding="utf-8")


def copy_the_conftest_into(folder: Path) -> None:
    (folder / "conftest.py").write_text(CONFTEST, encoding="utf-8", newline="\n")
    (folder / "hang_guards.py").write_text(HANG_GUARDS, encoding="utf-8", newline="\n")
