from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe"
SKIPPED = {"__pycache__"}
SKIPPED_AT_THE_ROOT = {"recordings", "build", "dist"}
Check = Callable[[Path], list[str]]
Toml = Mapping[str, object]


def listed_problems(
    found: Mapping[tuple[str, str], int],
    listed: Mapping[tuple[str, str], int],
    unlisted: Callable[[str, str, int], str],
    stale: Callable[[str, str, int, int], str],
) -> list[str]:
    problems = [
        unlisted(path, item, count)
        for (path, item), count in sorted(found.items())
        if count > listed.get((path, item), 0)
    ]
    problems += [
        stale(path, item, found.get((path, item), 0), count)
        for (path, item), count in sorted(listed.items())
        if found.get((path, item), 0) < count
    ]
    return problems


def python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for folder, subfolders, files in root.walk():
        skipped = SKIPPED | (SKIPPED_AT_THE_ROOT if folder == root else set())
        subfolders[:] = sorted(d for d in subfolders if not d.startswith(".") and d not in skipped)
        found += [folder / f for f in sorted(files) if f.endswith((".py", ".pyi"))]
    return found


def read_sources(root: Path, paths: Sequence[str]) -> dict[str, str]:
    files = [
        file
        for path in paths
        for file in ([root / path] if path.endswith(".py") else python_files(root / path))
        if file.suffix == ".py" and file.is_file()
    ]
    return {f.relative_to(root).as_posix(): f.read_text(encoding="utf-8") for f in files}


def toml_value(table: Toml, path: Sequence[str]) -> object:
    value: object = table
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def toml_table(table: Toml, path: Sequence[str]) -> Toml:
    value = toml_value(table, path)
    return value if isinstance(value, Mapping) else {}


def toml_list(table: Toml, path: Sequence[str]) -> list[object]:
    value = toml_value(table, path)
    return value if isinstance(value, list) else []


def toml_tables(table: Toml, path: Sequence[str]) -> list[Toml]:
    return [entry for entry in toml_list(table, path) if isinstance(entry, Mapping)]
