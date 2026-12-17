import io
import tarfile
import zipfile
from pathlib import Path

from tools.wheel import package_problems, sdist_problems, wheel_problems


def test_a_wheel_holds_only_the_package_and_its_typing_marker() -> None:
    good = [
        "pyscribe/__init__.py",
        "pyscribe/py.typed",
        "pyscribe/ui/theme.css",
        "pyscribe/ui/assets/pyscribe.ico",
        "pyscribe/ui/assets/pyscribe.png",
        "pyscribe_app-2.0.0.dist-info/METADATA",
    ]
    assert wheel_problems(good) == []
    assert wheel_problems(["pyscribe/__init__.py", "tools/checks.py", "tests/a.py"]) == [
        "The wheel holds files outside the package: ['tools/checks.py', 'tests/a.py']",
        "The wheel lacks pyscribe/py.typed, which the 'Typing :: Typed' classifier promises.",
        "The wheel lacks pyscribe/ui/theme.css, which the window's style sheet is read from.",
        (
            "The wheel lacks pyscribe/ui/assets/pyscribe.ico, which the window and the tab take "
            "their icon from."
        ),
        (
            "The wheel lacks pyscribe/ui/assets/pyscribe.png, which a window outside Windows "
            "takes its icon from."
        ),
    ]


def test_a_source_archive_holds_only_tracked_files_and_its_metadata() -> None:
    tracked = ["pyproject.toml", "src/pyscribe/__init__.py"]
    good = [
        "pyscribe_app-2.0.0",
        "pyscribe_app-2.0.0/PKG-INFO",
        "pyscribe_app-2.0.0/pyproject.toml.orig",
        "pyscribe_app-2.0.0/pyproject.toml",
        "pyscribe_app-2.0.0/src/pyscribe/__init__.py",
    ]
    assert sdist_problems(good, tracked) == []
    assert sdist_problems(
        [*good, "pyscribe_app-2.0.0/.env", "pyscribe_app-2.0.0/src"], tracked
    ) == ["The source archive holds files that are not tracked: ['.env']"]


def test_a_built_package_is_read_from_its_two_archives(tmp_path: Path) -> None:
    wheel, sdist = tmp_path / "p.whl", tmp_path / "p.tar.gz"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in (
            "pyscribe/py.typed",
            "pyscribe/ui/theme.css",
            "pyscribe/ui/assets/pyscribe.ico",
            "pyscribe/ui/assets/pyscribe.png",
            "notes.txt",
        ):
            archive.writestr(name, "")
    with tarfile.open(sdist, "w:gz") as archive:
        for name in ("p-1/PKG-INFO", "p-1/pyproject.toml", "p-1/secret.env"):
            archive.addfile(tarfile.TarInfo(name), io.BytesIO(b""))

    assert package_problems(wheel, sdist, ["pyproject.toml"]) == [
        "The wheel holds files outside the package: ['notes.txt']",
        "The source archive holds files that are not tracked: ['secret.env']",
    ]
