from pathlib import Path

TESTS = Path(__file__).parent
SHARED = ("conftest.py", "clock_guard.py", "disk_guard.py", "hang_guards.py")


def copy_the_conftest_into(folder: Path) -> None:
    for name in SHARED:
        text = (TESTS / name).read_text(encoding="utf-8")
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
