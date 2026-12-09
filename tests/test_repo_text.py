"""Encoding and layout rules for the text files of the repository."""

import re
from pathlib import Path

import pytest
from repo_files import ROOT

TEXT_SUFFIXES = {".py", ".pyi", ".toml", ".md", ".json", ".yaml", ".yml", ".txt", ".cfg"}
SKIP_DIRS = {"__pycache__", "recordings", "build", "dist"}
"""Skipped besides every hidden folder (.venv, .git, tool caches, editor settings)."""
CHECKED_HIDDEN_DIRS = {".github"}
# What umlauts and dashes turn into when UTF-8 is read as cp1252 and saved again (PowerShell 5.1).
MOJIBAKE = tuple(c.encode().decode("cp1252") for c in "äöüßéÄÖÜ\N{EN DASH}")


def _skipped(folder: str) -> bool:
    hidden = folder.startswith(".") and folder not in CHECKED_HIDDEN_DIRS
    return hidden or folder in SKIP_DIRS


def _text_files() -> list[Path]:
    found = []
    for folder, subfolders, files in ROOT.walk():
        subfolders[:] = sorted(d for d in subfolders if not _skipped(d))  # prune: never enter .venv
        found += [folder / f for f in sorted(files) if Path(f).suffix in TEXT_SUFFIXES]
    return found


DIRECTION_CONTROLS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
"""Marks and overrides that change how text reads without being seen (Trojan Source)."""


@pytest.mark.parametrize("path", _text_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_text_files_are_clean_utf8(path: Path) -> None:
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM: rewrite the file without it"
    text = data.decode("utf-8")  # raises if the file is not UTF-8
    found = [m for m in MOJIBAKE if m in text]
    assert not found, f"mis-encoded characters {found}: the file was saved in the wrong encoding"
    hidden = sorted({f"U+{ord(c):04X}" for c in DIRECTION_CONTROLS.findall(text)})
    assert not hidden, f"invisible direction controls {hidden}: write them as \\u escapes"


def test_no_comment_hangs_on_a_closing_bracket() -> None:
    """A trailing comment can make the formatter spread a call over lines it would not need.

    Put the comment on its own line above the statement instead.
    """
    hanging = re.compile(r"^[ \t]+[)\]}]+  # ", re.MULTILINE)
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{text.count('\n', 0, match.start()) + 1}"
        for path in _text_files()
        if path.suffix == ".py"
        for text in [path.read_text(encoding="utf-8")]
        for match in hanging.finditer(text)
    ]
    assert found == []
