import importlib
import runpy
import sys
from collections import Counter
from pathlib import Path

import pytest

from tools.checks import (
    CHECKS,
    allowed_suppressions,
    compare_suppressions,
    found_suppressions,
    python_files,
    run,
    suppressions,
    twin_functions,
    twins,
)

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


def _unjustified(path: str, code: str, count: int) -> str:
    return (
        f"{path}: '{code}' x{count} is not justified in tools/allowed_suppressions.toml; fix the "
        "cause instead, or ask for the suppression and list it there with its reason."
    )


def _repo(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def test_every_kind_of_suppression_is_found_with_its_code(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"src/m.py": SUPPRESSED})

    assert found_suppressions(root, python_files(root)) == Counter(
        {
            ("src/m.py", "noqa: SLF001"): 1,
            ("src/m.py", "type: ignore[arg-type]"): 1,
            ("src/m.py", "noqa:E501, PLR2004"): 1,
            ("src/m.py", "pragma: no cover"): 1,
            ("src/m.py", "noqa"): 1,
        }
    )


def test_hidden_and_generated_folders_are_not_checked(tmp_path: Path) -> None:
    root = _repo(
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


def test_a_suppression_needs_a_listed_reason_and_listings_must_stay_true() -> None:
    found = Counter({("a.py", "noqa: S603"): 2, ("b.py", "noqa: SLF001"): 1})
    allowed = Counter({("a.py", "noqa: S603"): 1, ("c.py", "noqa: T201"): 1})

    problems = compare_suppressions(found, allowed)

    assert problems == [
        _unjustified("a.py", "noqa: S603", 2),
        _unjustified("b.py", "noqa: SLF001", 1),
        "tools/allowed_suppressions.toml: c.py has 0 of 'noqa: T201', not 1; update the entry.",
    ]


def test_the_allowlist_counts_and_requires_reasons() -> None:
    listed = '[[allowed]]\npath = "a.py"\ncode = "noqa: S603"\ncount = 2\nreason = "argv list"\n'

    assert allowed_suppressions(listed) == Counter({("a.py", "noqa: S603"): 2})
    with pytest.raises(ValueError, match="reason"):
        allowed_suppressions('[[allowed]]\npath = "a.py"\ncode = "noqa"\nreason = " "\n')
    assert allowed_suppressions("") == Counter()


def test_suppressions_of_a_repository_are_checked_against_its_allowlist(tmp_path: Path) -> None:
    allowlist = '[[allowed]]\npath = "src/m.py"\ncode = "noqa: SLF001"\nreason = "documented"\n'
    root = _repo(
        tmp_path,
        {"src/m.py": f"a = 1  {MARK} noqa: SLF001\n", "tools/allowed_suppressions.toml": allowlist},
    )
    assert suppressions(root) == []

    dirty = f"a = 1  {MARK} noqa: SLF001\nb = 2  {MARK} type: ignore\n"
    (root / "src" / "m.py").write_text(dirty, "utf-8")
    assert [p.split(":", 1)[0] for p in suppressions(root)] == ["src/m.py"]


def test_the_same_body_twice_is_reported_but_short_bodies_and_docstrings_are_not() -> None:
    sources = {
        "a.py": TWIN.format(name="first"),
        "b.py": 'def second(a):\n    """Doc."""\n' + TWIN.format(name="x").split("\n", 1)[1],
        "c.py": "def short(a):\n    return a\n\n\ndef also_short(a):\n    return a\n",
        "d.py": "async def other(a):\n    b = a - 1\n    c = b * 2\n    return c\n",
    }

    assert twin_functions(sources) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 second"
    ]


def test_twins_of_a_repository_are_found_in_its_python_files(tmp_path: Path) -> None:
    root = _repo(
        tmp_path, {"a.py": TWIN.format(name="one"), "b.py": TWIN.format(name="two"), "c.pyi": ""}
    )

    assert len(twins(root)) == 1


def test_run_reports_problems_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def clean(root: Path) -> list[str]:
        del root
        return []

    def dirty(root: Path) -> list[str]:
        return [f"problem in {root.name}"]

    checks = {"clean": clean, "dirty": dirty}

    assert run(checks, ["clean"], tmp_path) == 0
    assert run(checks, ["clean", "dirty"], tmp_path) == 1
    assert capsys.readouterr().err == f"problem in {tmp_path.name}\n"
    assert run(checks, ["nope"], tmp_path) == 2
    assert run(checks, [], tmp_path) == 2
    assert "Name a check: clean, dirty." in capsys.readouterr().err


def test_the_repository_passes_its_own_checks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["tools", *CHECKS])

    with pytest.raises(SystemExit) as exited:
        runpy.run_module("tools", run_name="__main__")

    assert exited.value.code == 0, capsys.readouterr().err


def test_importing_the_entry_point_runs_nothing() -> None:
    assert importlib.import_module("tools.__main__").run is run
