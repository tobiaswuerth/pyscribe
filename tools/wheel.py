import tarfile
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

WHEEL_PREFIXES = ("pyscribe/", "pyscribe_app-")
WHEEL_REQUIRED = {
    "pyscribe/py.typed": "which the 'Typing :: Typed' classifier promises",
    "pyscribe/ui/theme.css": "which the window's style sheet is read from",
    "pyscribe/ui/assets/pyscribe.ico": "which the window and the tab take their icon from",
    "pyscribe/ui/assets/pyscribe.png": "which a window outside Windows takes its icon from",
}
SDIST_WRITTEN = frozenset({"PKG-INFO", "pyproject.toml.orig"})
"""What the build backend writes into a source archive besides the tracked files."""


def wheel_problems(names: Iterable[str]) -> list[str]:
    files = list(names)
    stray = [name for name in files if not name.startswith(WHEEL_PREFIXES)]
    problems = [f"The wheel holds files outside the package: {stray}"] if stray else []
    problems.extend(
        f"The wheel lacks {name}, {reason}."
        for name, reason in WHEEL_REQUIRED.items()
        if name not in files
    )
    return problems


def sdist_problems(names: Iterable[str], tracked: Iterable[str]) -> list[str]:
    files = set(tracked)
    folders = {str(folder) for file in files for folder in PurePosixPath(file).parents}
    inside = (name.partition("/")[2] for name in names)  # below its one top folder
    stray = [
        name
        for name in inside
        if name and name not in SDIST_WRITTEN and name not in files and name not in folders
    ]
    return [f"The source archive holds files that are not tracked: {stray}"] if stray else []


def package_problems(wheel: Path, sdist: Path, tracked: Iterable[str]) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        wheel_files = archive.namelist()
    with tarfile.open(sdist) as archive:
        sdist_files = archive.getnames()
    return wheel_problems(wheel_files) + sdist_problems(sdist_files, tracked)
