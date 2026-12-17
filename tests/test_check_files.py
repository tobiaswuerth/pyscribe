from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.files import (
    files_under,
    python_files,
    read_sources,
    toml_list,
    toml_table,
    toml_tables,
    toml_value,
)

PYPROJECT = {
    "project": {"name": "x", "dependencies": ["a>=1"]},
    "tool": {"mypy": {"strict": True, "overrides": [{"module": "m"}, "not a table"]}},
}


def test_hidden_and_generated_folders_are_not_checked(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            ".venv/x.py": "",
            "dist/y.py": "",
            "src/__pycache__/z.py": "",
            "src/a.pyi": "",
            "b.txt": "",
        },
    )

    assert python_files(root) == [root / "src" / "a.pyi"]


def test_a_package_named_like_a_generated_folder_is_checked(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {"src/pyscribe/build/a.py": "", "src/pyscribe/dist/b.py": "", "tests/recordings/c.py": ""},
    )

    assert python_files(root) == [
        root / "src" / "pyscribe" / "build" / "a.py",
        root / "src" / "pyscribe" / "dist" / "b.py",
        root / "tests" / "recordings" / "c.py",
    ]


def test_a_folder_read_on_its_own_skips_no_folder_named_like_a_generated_one(
    tmp_path: Path,
) -> None:
    root = write_repo(tmp_path, {"tests/recordings/c.py": "x = 1\n", "tests/__pycache__/d.py": ""})

    assert read_sources(root, ("tests",)) == {"tests/recordings/c.py": "x = 1\n"}


def test_a_named_path_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    root = write_repo(tmp_path, {"src/a.py": "x = 1\n", "noxfile.py": ""})

    with pytest.raises(FileNotFoundError, match=r"tests.*renamed"):
        read_sources(root, ("src", "tests"))
    with pytest.raises(FileNotFoundError, match=r"setup\.py"):
        read_sources(root, ("setup.py",))
    assert read_sources(root, ("src", "noxfile.py")) == {"src/a.py": "x = 1\n", "noxfile.py": ""}


def test_text_files_include_the_checked_hidden_folders_and_nested_generated_names(
    tmp_path: Path,
) -> None:
    root = write_repo(
        tmp_path,
        {
            ".github/ci.yml": "",
            ".venv/x.yml": "",
            "dist/y.yml": "",
            "docs/build/z.yml": "",
            "docs/a.txt": "",
        },
    )

    assert files_under(root, {".yml"}, checked_hidden={".github"}) == [
        root / ".github" / "ci.yml",
        root / "docs" / "build" / "z.yml",
    ]


def test_toml_values_are_read_along_their_path() -> None:
    assert toml_value(PYPROJECT, ("tool", "mypy", "strict")) is True
    assert toml_table(PYPROJECT, ("project",)) == {"name": "x", "dependencies": ["a>=1"]}
    assert toml_list(PYPROJECT, ("project", "dependencies")) == ["a>=1"]
    assert toml_tables(PYPROJECT, ("tool", "mypy", "overrides")) == [{"module": "m"}]


def test_a_missing_toml_value_reads_as_nothing() -> None:
    assert toml_value(PYPROJECT, ("tool", "ruff", "lint")) is None
    assert toml_value(PYPROJECT, ("project", "name", "first")) is None
    assert toml_table(PYPROJECT, ("tool", "ruff")) == {}
    assert toml_list(PYPROJECT, ("dependency-groups", "dev")) == []
    assert toml_tables(PYPROJECT, ("tool", "importlinter", "contracts")) == []


def test_a_toml_value_of_another_kind_reads_as_empty() -> None:
    assert toml_table(PYPROJECT, ("project", "dependencies")) == {}
    assert toml_list(PYPROJECT, ("tool", "mypy")) == []
    assert toml_tables(PYPROJECT, ("project", "name")) == []
