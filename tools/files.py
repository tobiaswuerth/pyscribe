"""What the repository checks share: where the repository is and which files they read."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe"
SKIPPED = {"__pycache__", "recordings", "build", "dist"}
"""Folders never checked, besides hidden ones (.venv, .git, .nox, caches)."""
Check = Callable[[Path], list[str]]
Toml = Mapping[str, object]
"""A parsed TOML document or table; read its values with the `toml_*` functions."""


def python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for folder, subfolders, files in root.walk():
        subfolders[:] = sorted(d for d in subfolders if not d.startswith(".") and d not in SKIPPED)
        found += [folder / f for f in sorted(files) if f.endswith((".py", ".pyi"))]
    return found


def read_sources(root: Path, paths: Sequence[str]) -> dict[str, str]:
    """Read the Python files of these folders and files of the repository, by relative path."""
    files = [
        file
        for path in paths
        for file in ([root / path] if path.endswith(".py") else python_files(root / path))
        if file.suffix == ".py" and file.is_file()
    ]
    return {f.relative_to(root).as_posix(): f.read_text(encoding="utf-8") for f in files}


def toml_value(table: Toml, path: Sequence[str]) -> object:
    """Return the value at the path of keys; None where a key or a table on the way is missing."""
    value: object = table
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def toml_table(table: Toml, path: Sequence[str]) -> Toml:
    """Return the table at the path of keys, or an empty one where there is none."""
    value = toml_value(table, path)
    return value if isinstance(value, Mapping) else {}


def toml_list(table: Toml, path: Sequence[str]) -> list[object]:
    """Return the array at the path of keys, or an empty one where there is none."""
    value = toml_value(table, path)
    return value if isinstance(value, list) else []


def toml_tables(table: Toml, path: Sequence[str]) -> list[Toml]:
    """Return the tables of the array of tables at the path of keys, skipping other entries."""
    return [entry for entry in toml_list(table, path) if isinstance(entry, Mapping)]
