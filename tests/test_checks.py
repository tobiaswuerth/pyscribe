import importlib
import runpy
import sys
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from tools.checks import (
    ALLOWED_PER_FILE_IGNORES,
    CHECKS,
    allowed_suppressions,
    compare_suppressions,
    declared_dependencies,
    dependencies,
    found_suppressions,
    loosened_settings,
    python_files,
    run,
    settings,
    suppressions,
    twin_functions,
    twins,
    undeclared_imports,
    wheel_problems,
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


@pytest.mark.parametrize(
    ("comment", "code"),
    [
        ("pragma: no branch", "pragma: no branch"),
        ("pragma:  NO COVER", "pragma: no cover"),
        ("ruff: noqa", "ruff: noqa"),
        ("ruff: noqa: E501, S101", "ruff: noqa: E501, S101"),
        ("flake8: noqa", "flake8: noqa"),
        ("NOQA", "noqa"),
        ("Noqa: slf001", "noqa: SLF001"),
        ("TYPE: IGNORE[arg-type]", "type: ignore[arg-type]"),
        ("mypy: ignore-errors", "mypy: ignore-errors"),
        ("fmt: off", "fmt: off"),
        ("fmt: skip", "fmt: skip"),
        ("pyright: ignore", "pyright: ignore"),
        ("pyright: ignore[reportGeneralTypeIssues]", "pyright: ignore[reportGeneralTypeIssues]"),
        ("nosec", "nosec"),
        ("nosec B101", "nosec"),
    ],
)
def test_every_way_to_switch_a_check_off_is_found_in_any_case(
    tmp_path: Path, comment: str, code: str
) -> None:
    root = _repo(tmp_path, {"m.py": f"x = 1  {MARK} {comment}\n"})

    assert found_suppressions(root, python_files(root)) == Counter({("m.py", code): 1})


@pytest.mark.parametrize(
    "comment", ["no cover needed", "fmt: offset", "type: ignored", "nosecurity", "ruff: format"]
)
def test_words_that_only_start_like_a_suppression_are_not_one(tmp_path: Path, comment: str) -> None:
    root = _repo(tmp_path, {"m.py": f"x = 1  {MARK} {comment}\n"})

    assert found_suppressions(root, python_files(root)) == Counter()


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
    found = Counter({("b.py", "noqa: SLF001"): 1, ("a.py", "noqa: S603"): 2})
    allowed = Counter(
        {("d.py", "noqa: T201"): 1, ("a.py", "noqa: S603"): 1, ("c.py", "noqa: T201"): 1}
    )

    problems = compare_suppressions(found, allowed)

    assert problems == [
        _unjustified("a.py", "noqa: S603", 2),
        _unjustified("b.py", "noqa: SLF001", 1),
        "tools/allowed_suppressions.toml: c.py has 0 of 'noqa: T201', not 1; update the entry.",
        "tools/allowed_suppressions.toml: d.py has 0 of 'noqa: T201', not 1; update the entry.",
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


def _twin_places(**sources: str) -> list[str]:
    return twin_functions({f"{name}.py": text for name, text in sources.items()})


def test_twins_are_listed_by_file_name_whatever_the_order_they_were_read_in() -> None:
    other = TWIN.format(name="second")

    assert _twin_places(b=other, a=TWIN.format(name="first")) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 second"
    ]


def test_a_copy_with_renamed_variables_is_still_a_twin() -> None:
    renamed = "def other(x):\n    y = x + 1\n    z = y * 2\n    return z\n"

    assert _twin_places(a=TWIN.format(name="first"), b=renamed) == [
        "Same body written twice; keep one function and call it: a.py:1 first, b.py:1 other"
    ]


def test_renamed_loop_with_except_and_comprehension_variables_is_still_a_twin() -> None:
    body = (
        "def {name}({a}):\n"
        "    {t} = []\n"
        "    for {i} in {a}:\n"
        "        try:\n"
        "            {t}.append(parse({i}))\n"
        "        except ValueError as {e}:\n"
        "            log({e}, [{k} for {k} in {t}])\n"
        "    return {t}\n"
    )
    first = body.format(name="f", a="items", t="out", i="item", e="error", k="key")
    second = body.format(name="g", a="rows", t="res", i="row", e="exc", k="cell")

    assert len(_twin_places(a=first, b=second)) == 1


def test_bodies_that_differ_in_what_they_call_or_how_names_relate_are_not_twins() -> None:
    sources = {
        "first": "def f(a, b):\n    c = a - b\n    d = c * 2\n    return d\n",
        "swapped": "def g(b, a):\n    c = a - b\n    d = c * 2\n    return d\n",
        "other_number": "def h(a, b):\n    c = a - b\n    d = c * 3\n    return d\n",
        "calls_load": "def i(a):\n    b = load(a)\n    c = b.size\n    return c\n",
        "calls_store": "def j(a):\n    b = store(a)\n    c = b.size\n    return c\n",
        "other_attribute": "def k(a):\n    b = load(a)\n    c = b.length\n    return c\n",
        "global_a": "def m(a):\n    b = a - LIMIT\n    c = b * 2\n    return c\n",
        "global_b": "def n(a):\n    b = a - OTHER\n    c = b * 2\n    return c\n",
    }

    assert _twin_places(**sources) == []


def test_a_function_nested_in_a_twin_does_not_change_how_the_outer_one_compares() -> None:
    outer = (
        "def {name}(a):\n"
        "    {kind} {helper}(b):\n"
        "        c = b + a\n"
        "        return c\n"
        "    d = {helper}(a)\n"
        "    return d\n"
    )
    first = outer.format(name="one", kind="def", helper="inner")
    second = outer.format(name="two", kind="def", helper="helper")
    third = outer.format(name="three", kind="async def", helper="helper")

    assert _twin_places(a=first, b=second) == [
        "Same body written twice; keep one function and call it: a.py:1 one, b.py:1 two"
    ]
    assert _twin_places(a=second, b=third) == []
    fourth = outer.format(name="four", kind="async def", helper="other")
    assert _twin_places(a=third, b=fourth) == [
        "Same body written twice; keep one function and call it: a.py:1 three, b.py:1 four"
    ]


def test_varargs_keyword_only_and_positional_only_parameters_are_local_names() -> None:
    body = (
        "def {name}({signature}):\n"
        "    total = {p} + {v}[0] + {k} + {w}['x']\n"
        "    twice = total + {p}\n"
        "    return twice\n"
    )
    first = body.format(name="f", signature="p, /, *v, k, **w", p="p", v="v", k="k", w="w")
    second = body.format(name="g", signature="q, /, *r, s, **t", p="q", v="r", k="s", w="t")

    assert len(_twin_places(a=first, b=second)) == 1


def _config(**tool: object) -> dict[str, object]:
    return {"tool": tool}


def test_settings_that_stay_as_pinned_pass() -> None:
    config = _config(
        coverage={"run": {"branch": True}, "report": {"fail_under": 100}},
        mypy={"strict": True},
        ruff={"lint": {"per-file-ignores": {"tests/**": ["S101"], "scripts/**": ["T201"]}}},
    )

    assert loosened_settings(config) == []
    pinned = {glob: sorted(codes) for glob, codes in ALLOWED_PER_FILE_IGNORES.items()}
    assert loosened_settings(_config(ruff={"lint": {"per-file-ignores": pinned}})) == []
    assert loosened_settings({}) == []


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("run", "omit"),
        ("report", "omit"),
        ("report", "exclude_lines"),
        ("report", "exclude_also"),
        ("report", "partial_branches"),
    ],
)
def test_coverage_settings_that_hide_code_are_rejected(section: str, key: str) -> None:
    config = _config(coverage={section: {key: ["x"]}})

    assert loosened_settings(config) == [
        (
            f"pyproject.toml: [tool.coverage.{section}] {key} hides code from coverage; "
            "test the code instead."
        )
    ]


def test_mypy_that_stops_reporting_errors_is_rejected() -> None:
    config = _config(
        mypy={
            "ignore_errors": True,
            "overrides": [
                {"module": "a", "ignore_missing_imports": True},
                {"module": ["b", "c"], "ignore_errors": True},
            ],
        }
    )

    assert loosened_settings(config) == [
        "pyproject.toml: [tool.mypy] ignore_errors silences type errors; fix them instead.",
        (
            "pyproject.toml: [[tool.mypy.overrides]] for ['b', 'c'] sets ignore_errors; fix the "
            "errors instead."
        ),
    ]


@pytest.mark.parametrize("key", ["per-file-ignores", "extend-per-file-ignores"])
def test_ruff_ignores_beyond_the_pinned_set_are_rejected(key: str) -> None:
    ignores = {
        "tests/**": ["S101", "ANN001"],
        "src/**": ["T201", "E501", "B008", "ANN001"],
        "scripts/**": ["T201"],
    }
    config = _config(ruff={"lint": {key: ignores}})

    fix = "fix the code instead, or ask to add it to ALLOWED_PER_FILE_IGNORES in tools/checks.py."
    start = f"pyproject.toml: [tool.ruff.lint.{key}]"
    assert loosened_settings(config) == [
        f'{start} "tests/**" ignores ANN001; {fix}',
        f'{start} "src/**" ignores ANN001, B008, E501, T201; {fix}',
    ]


def test_settings_of_a_repository_are_read_from_its_pyproject(tmp_path: Path) -> None:
    root = _repo(tmp_path, {"pyproject.toml": "[tool.coverage.report]\nfail_under = 100\n"})
    assert settings(root) == []

    (root / "pyproject.toml").write_text('[tool.coverage.report]\nomit = ["x.py"]\n', "utf-8")
    assert len(settings(root)) == 1


PYPROJECT = (
    "[project]\n"
    "dependencies = [\n"
    '  "Fast_API>=1",\n'
    "  \"pywebview[pyside6]>=6; sys_platform == 'linux'\",\n"
    '  "onnx-asr[hub]>=0.12",\n'
    '  "pyannote-audio",\n'
    '  "python-multipart==0.0.20",\n'
    '  "zope.interface>1",\n'
    "]\n"
    "[dependency-groups]\n"
    'dev = ["pytest"]\n'
)


def test_declared_dependencies_are_normalised_without_extras_markers_or_versions() -> None:
    assert declared_dependencies(tomllib.loads(PYPROJECT)) == {
        "fast-api",
        "pywebview",
        "onnx-asr",
        "pyannote-audio",
        "python-multipart",
        "zope-interface",
    }


def _undeclared(distribution: str, files: str) -> str:
    return (
        f"{distribution} is imported in {files} but not declared; "
        f"add '{distribution}' to [project] dependencies in pyproject.toml."
    )


def test_every_third_party_import_must_be_a_declared_dependency() -> None:
    declared = {"fast-api", "pywebview", "onnx-asr", "pyannote-audio", "python-multipart", "numpy"}
    sources = {
        "src/pyscribe/a.py": (
            "from __future__ import annotations\nimport os\nimport numpy as np\n"
            "import fast_api.routing\nimport pyscribe.b\nfrom . import b\nfrom .b import c\n"
            "import webview\nfrom onnx_asr import load\nfrom pyannote.audio import Pipeline\n"
            "import multipart\nimport starlette.requests\n"
        ),
        "src/pyscribe/sub/b.py": (
            "from collections import abc\n"
            "def f():\n    from huggingface_hub import hf_hub_download\n    import starlette\n"
            "if True:\n    import ctranslate2\n"
        ),
    }

    newest_file_first = dict(reversed(sources.items()))
    assert undeclared_imports(newest_file_first, declared) == [
        _undeclared("ctranslate2", "src/pyscribe/sub/b.py"),
        _undeclared("huggingface-hub", "src/pyscribe/sub/b.py"),
        _undeclared("starlette", "src/pyscribe/a.py, src/pyscribe/sub/b.py"),
    ]
    assert undeclared_imports({}, set()) == []


def test_dependencies_of_a_repository_are_checked_in_its_package_only(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "pyproject.toml": '[project]\ndependencies = ["numpy>=2"]\n',
            "src/pyscribe/a.py": "import numpy\nimport requests\n",
            "tests/test_a.py": "import pytest\n",
            "src/pyscribe/stubs.pyi": "import nothing\n",
        },
    )

    assert dependencies(root) == [_undeclared("requests", "src/pyscribe/a.py")]


def test_a_wheel_holds_only_the_package_and_its_typing_marker() -> None:
    good = [
        "pyscribe/__init__.py",
        "pyscribe/py.typed",
        "pyscribe_app-2.0.0.dist-info/METADATA",
    ]
    assert wheel_problems(good) == []
    assert wheel_problems(["pyscribe/__init__.py", "tools/checks.py", "tests/a.py"]) == [
        "The wheel holds files outside the package: ['tools/checks.py', 'tests/a.py']",
        "The wheel lacks pyscribe/py.typed, which the 'Typing :: Typed' classifier promises.",
    ]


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
