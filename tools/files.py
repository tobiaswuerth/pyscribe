import tomllib
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe"
SKIPPED = {"__pycache__"}
SKIPPED_AT_THE_ROOT = {"recordings", "build", "dist"}
PYTHON_SUFFIXES = {".py", ".pyi"}
Check = Callable[[Path], list[str]]
Toml = Mapping[str, object]


def allowed_entries(text: str, item: str, what: str) -> Counter[tuple[str, str]]:
    """Read an allowlist: each entry names a path, the `item` allowed there, a count and why."""
    allowed: Counter[tuple[str, str]] = Counter()
    for entry in tomllib.loads(text).get("allowed", []):
        if not str(entry.get("reason", "")).strip():
            msg = f"{entry.get('path')}: give each allowed {what} a reason."
            raise ValueError(msg)
        allowed[(entry["path"], entry[item])] += int(entry.get("count", 1))
    return allowed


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


def files_under(
    root: Path,
    suffixes: Collection[str],
    *,
    checked_hidden: Collection[str] = (),
    generated: Collection[str] = SKIPPED_AT_THE_ROOT,
) -> list[Path]:
    found: list[Path] = []
    for folder, subfolders, files in root.walk():
        skipped = SKIPPED | (set(generated) if folder == root else set())
        subfolders[:] = sorted(
            d
            for d in subfolders
            if d not in skipped and (not d.startswith(".") or d in checked_hidden)
        )
        found += [folder / f for f in sorted(files) if Path(f).suffix in suffixes]
    return found


def python_files(root: Path) -> list[Path]:
    return files_under(root, PYTHON_SUFFIXES)


def read_sources(root: Path, paths: Sequence[str]) -> dict[str, str]:
    for path in paths:
        if not (root / path).exists():
            msg = (
                f"{path}: a check reads this path, but it does not exist; if it was renamed or "
                "removed, change the paths of the check."
            )
            raise FileNotFoundError(msg)
    files = [
        file
        for path in paths
        for file in (
            [root / path]
            if path.endswith(".py")
            else files_under(root / path, {".py"}, generated=())
        )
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
