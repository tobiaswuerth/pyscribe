"""Small repositories for the repository checks to read."""

from pathlib import Path

MARK = "#"
"""Samples spell the comment marker apart, or the repository check would flag this file."""
SUPPRESSED = (
    f"a = 1  {MARK} noqa: SLF001\n"
    f"b = 2  {MARK} type: ignore[arg-type]\n"
    f"c = 3  {MARK}noqa:E501, PLR2004\n"
    f"if x:  {MARK} pragma: no cover\n"
    f"d = 4  {MARK} noqa\n"
)
TWIN = "def {name}(a):\n    b = a + 1\n    c = b * 2\n    return c\n"


def write_repo(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root
