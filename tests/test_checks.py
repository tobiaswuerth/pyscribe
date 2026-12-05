import copy
import gc
import importlib
import multiprocessing as mp
import os
import re
import runpy
import sys
import tomllib
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import coverage.config
import pytest

from tools.checks import (
    ALLOWED_ENTRIES,
    ALLOWED_PER_FILE_IGNORES,
    CHECKS,
    REQUIRED_ENTRIES,
    REQUIRED_SETTINGS,
    allowed_suppressions,
    compare_suppressions,
    declared_dependencies,
    dependencies,
    domain,
    domain_imports,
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
from tools.stubs import stubbed_modules, stubs, stubtest_output

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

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
        ('mypy: disable-error-code="arg-type"', "mypy: disable-error-code"),
        ("mypy: allow-untyped-defs", "mypy: allow-untyped-defs"),
        ("pragma no cover", "pragma: no cover"),
        ("pragma nocover", "pragma: no cover"),
        ("PRAGMA NO COVER", "pragma: no cover"),
        ("pragma no branch", "pragma: no branch"),
        ("pyright: basic", "pyright: basic"),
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


def test_every_comment_coverage_excludes_by_default_is_found(tmp_path: Path) -> None:
    patterns = [*coverage.config.DEFAULT_EXCLUDE[:1], *coverage.config.DEFAULT_PARTIAL]
    spellings = ["pragma: no cover", "pragma no cover", "PRAGMA:NO COVER", "pragma:no branch"]
    for spelling in spellings:
        assert any(re.search(pattern, f"{MARK} {spelling}") for pattern in patterns)
        root = _repo(tmp_path, {"m.py": f"x = 1  {MARK} {spelling}\n"})
        assert found_suppressions(root, python_files(root)), spelling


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


def test_catching_an_error_without_naming_it_is_part_of_the_body() -> None:
    body = (
        "def {name}(a):\n"
        "    try:\n"
        "        b = parse(a)\n"
        "    except ValueError{alias}:\n"
        "        b = None\n"
        "    return b\n"
    )
    unnamed = body.format(name="f", alias="")

    assert len(_twin_places(a=unnamed, b=body.format(name="g", alias=""))) == 1
    assert _twin_places(a=unnamed, b=body.format(name="g", alias=" as error")) == []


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


def _set(tool: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    table = tool
    for key in path[:-1]:
        table = table.setdefault(key, {})
    table[path[-1]] = value


def _gate() -> dict[str, Any]:
    """Build a configuration that keeps every pinned setting, from the pins themselves."""
    tool: dict[str, Any] = {}
    for path, wanted in REQUIRED_SETTINGS.items():
        _set(tool, path, copy.deepcopy(wanted))
    for path, required in REQUIRED_ENTRIES.items():
        _set(tool, path, sorted(required))
    return {"tool": tool}


def _with(path: tuple[str, ...], value: object) -> dict[str, Any]:
    config = _gate()
    _set(config["tool"], path, value)
    return config


def _where(path: tuple[str, ...]) -> str:
    return f"[tool.{'.'.join(path[:-1])}] {path[-1]}"


def test_settings_that_stay_as_pinned_pass() -> None:
    config = _gate()
    assert loosened_settings(config) == []
    pinned = {glob: sorted(codes) for glob, codes in ALLOWED_PER_FILE_IGNORES.items()}
    config["tool"]["ruff"]["lint"]["per-file-ignores"] = pinned
    for path, allowed in ALLOWED_ENTRIES.items():
        _set(config["tool"], path, sorted(allowed))
    assert loosened_settings(config) == []


def test_the_pins_describe_the_real_configuration() -> None:
    assert settings(Path(__file__).resolve().parents[1]) == []


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("coverage", "report", "fail_under"), 99),
        (("coverage", "report", "fail_under"), 1),
        (("coverage", "report", "precision"), 0),
        (("coverage", "run", "branch"), False),
        (("coverage", "run", "source"), ["pyscribe"]),
        (("mypy", "strict"), False),
        (("mypy", "warn_unreachable"), False),
        (("ruff", "lint", "select"), ["E", "F"]),
        (("pytest", "ini_options", "timeout"), 0),
        (("pytest", "ini_options", "timeout"), 600),
        (("pytest", "ini_options", "addopts"), "-q"),
    ],
)
def test_a_pinned_value_that_changes_is_rejected(path: tuple[str, ...], value: object) -> None:
    expected = (
        f"pyproject.toml: {_where(path)} must be {REQUIRED_SETTINGS[path]!r}; "
        "the gate is not loosened to get green."
    )
    assert expected in loosened_settings(_with(path, value))


def test_a_pinned_value_that_is_missing_is_rejected() -> None:
    config = _gate()
    del config["tool"]["coverage"]["report"]["fail_under"]

    assert len(loosened_settings(config)) == 1
    assert len(loosened_settings({})) == len(REQUIRED_SETTINGS) + len(REQUIRED_ENTRIES)


@pytest.mark.parametrize(
    ("path", "entry"),
    [
        (("ruff", "lint", "ignore"), "E501"),
        (("pytest", "ini_options", "filterwarnings"), "ignore"),
        (("mypy", "enable_error_code"), "no-any-return"),
        (("vulture", "ignore_names"), "*Backend"),
    ],
)
def test_an_entry_beyond_the_allowed_ones_is_rejected(path: tuple[str, ...], entry: str) -> None:
    entries = sorted(REQUIRED_ENTRIES.get(path, frozenset()) | {entry})

    expected = (
        f"pyproject.toml: {_where(path)} lists {entry}; fix the code instead, "
        "or ask to add it to ALLOWED_ENTRIES in tools/checks.py."
    )
    assert loosened_settings(_with(path, entries)) == [expected]


@pytest.mark.parametrize(
    ("path", "entry"),
    [
        (("mypy", "enable_error_code"), "truthy-bool"),
        (("pytest", "ini_options", "filterwarnings"), "error"),
    ],
)
def test_an_entry_that_must_stay_cannot_be_dropped(path: tuple[str, ...], entry: str) -> None:
    [problem] = loosened_settings(_with(path, []))

    assert problem.startswith(f"pyproject.toml: {_where(path)} must list ")
    assert entry in problem


@pytest.mark.parametrize(
    ("section", "key"),
    [
        ("run", "omit"),
        ("run", "include"),
        ("report", "omit"),
        ("report", "include"),
        ("report", "exclude_lines"),
        ("report", "exclude_also"),
        ("report", "partial_branches"),
    ],
)
def test_coverage_settings_that_hide_code_are_rejected(section: str, key: str) -> None:
    config = _with(("coverage", section, key), ["x"])

    assert loosened_settings(config) == [
        (
            f"pyproject.toml: [tool.coverage.{section}] {key} hides code from coverage; "
            "test the code instead."
        )
    ]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("ignore_errors", True),
        ("disable_error_code", ["arg-type"]),
        ("allow_untyped_defs", True),
        ("disallow_untyped_defs", False),
        ("warn_return_any", False),
        ("check_untyped_defs", False),
    ],
)
def test_mypy_that_stops_reporting_errors_is_rejected(key: str, value: object) -> None:
    config = _gate()
    config["tool"]["mypy"][key] = value
    config["tool"]["mypy"]["overrides"] = [
        {"module": "a", "ignore_missing_imports": True, "disallow_any_generics": True},
        {"module": ["b", "c"], key: value},
    ]

    assert loosened_settings(config) == [
        f"pyproject.toml: [tool.mypy] {key} loosens type checking; fix the code instead.",
        (
            f"pyproject.toml: [[tool.mypy.overrides]] for ['b', 'c'] sets {key}, "
            "which loosens type checking; fix the code instead."
        ),
    ]


@pytest.mark.parametrize(
    ("path", "key"),
    [
        (("ruff",), "exclude"),
        (("ruff",), "extend-exclude"),
        (("ruff", "lint"), "exclude"),
        (("ruff", "lint"), "extend-ignore"),
    ],
)
def test_ruff_settings_that_take_code_out_of_linting_are_rejected(
    path: tuple[str, ...], key: str
) -> None:
    config = _with((*path, key), ["x"])

    expected = (
        f"pyproject.toml: [tool.{'.'.join(path)}] {key} takes code or rules out of the "
        "linting; fix the code instead."
    )
    assert loosened_settings(config) == [expected]


@pytest.mark.parametrize("key", ["per-file-ignores", "extend-per-file-ignores"])
def test_ruff_ignores_beyond_the_pinned_set_are_rejected(key: str) -> None:
    ignores = {
        "tests/**": ["S101", "ANN001"],
        "src/**": ["T201", "E501", "B008", "ANN001"],
        "scripts/**": ["T201"],
    }
    config = _with(("ruff", "lint", key), ignores)

    fix = "fix the code instead, or ask to add it to ALLOWED_PER_FILE_IGNORES in tools/checks.py."
    start = f"pyproject.toml: [tool.ruff.lint.{key}]"
    assert loosened_settings(config) == [
        f'{start} "tests/**" ignores ANN001; {fix}',
        f'{start} "src/**" ignores ANN001, B008, E501, T201; {fix}',
    ]


def test_settings_of_a_repository_are_read_from_its_pyproject(tmp_path: Path) -> None:
    real = Path(__file__).resolve().parents[1] / "pyproject.toml"
    root = _repo(tmp_path, {"pyproject.toml": ""})
    assert len(settings(root)) == len(REQUIRED_SETTINGS) + len(REQUIRED_ENTRIES)

    (root / "pyproject.toml").write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    assert settings(root) == []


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


def test_the_command_line_runs_the_checks_it_is_given_by_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["tools", "nope"])

    with pytest.raises(SystemExit) as exited:
        runpy.run_module("tools", run_name="__main__")

    assert exited.value.code == 2
    assert f"Name a check: {', '.join([*CHECKS, 'stubs'])}." in capsys.readouterr().err


def test_importing_the_entry_point_runs_nothing() -> None:
    assert importlib.import_module("tools.__main__").run is run


def test_stubs_are_found_by_library_name_with_namespace_packages_spelled_out(
    tmp_path: Path,
) -> None:
    typings = tmp_path / "typings"
    for name in ("alpha/__init__.pyi", "beta.pyi", "ns/inner/__init__.pyi", "ns/other.pyi"):
        _repo(typings, {name: ""})

    assert stubbed_modules(typings) == ["alpha", "beta", "ns.inner", "ns.other"]


def test_a_stub_that_disagrees_with_its_library_is_reported_but_a_partial_one_is_not(
    tmp_path: Path,
) -> None:
    _repo(tmp_path / "typings", {"lib.pyi": ""})
    asked: list[tuple[Sequence[str], Path]] = []
    said = (
        'lib.f is inconsistent, stub does not have parameter "extra"\n'
        'lib.g is inconsistent, runtime parameter "x" is not keyword-only\n'
        "lib.C is inconsistent, metaclass differs\n"
        "lib.Word is not present at runtime\n"
        "\n"
        'lib.h is inconsistent, stub parameter "index" differs from runtime parameter "n"\n'
    )

    def compare(modules: Sequence[str], typings: Path) -> str:
        asked.append((modules, typings))
        return said

    problems = stubs(tmp_path, compare)

    assert asked == [(["lib"], tmp_path / "typings")]
    fix = "; fix the stub to match the library."
    assert problems == [
        "typings: lib.Word is not present at runtime" + fix,
        'typings: lib.h is inconsistent, stub parameter "index" differs from runtime parameter "n"'
        + fix,
    ]


@pytest.mark.parametrize(
    ("platform", "checked"),
    [
        ("win32", ["common", "pyaudiowpatch"]),
        ("linux", ["common", "soundcard"]),
        ("darwin", ["catap", "common", "sounddevice"]),
    ],
)
def test_a_stub_of_a_library_that_installs_on_one_os_is_checked_on_that_os_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, platform: str, checked: list[str]
) -> None:
    names = ["common", "pyaudiowpatch", "soundcard", "sounddevice", "catap"]
    _repo(tmp_path / "typings", {f"{name}.pyi": "" for name in names})
    monkeypatch.setattr(sys, "platform", platform)
    asked: list[Sequence[str]] = []

    def compare(modules: Sequence[str], typings: Path) -> str:
        del typings
        asked.append(modules)
        return ""

    assert stubs(tmp_path, compare) == []
    assert sorted(asked[0]) == checked


def _demo_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Install a one-function library and a stub that misnames a parameter; return the stubs."""
    library = tmp_path / "lib"
    _repo(library, {"stubbed_demo.py": "def add(first, second):\n    return first + second\n"})
    monkeypatch.syspath_prepend(str(library))
    stub = {"stubbed_demo.pyi": "def add(first: int, other: int) -> int: ...\n"}
    return _repo(tmp_path / "typings", stub)


@pytest.mark.parametrize("before", [None, "elsewhere"])
def test_the_real_stubtest_compares_a_stub_with_the_installed_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str | None
) -> None:
    typings = _demo_library(tmp_path, monkeypatch)
    if before is None:
        monkeypatch.delenv("MYPYPATH", raising=False)
    else:
        monkeypatch.setenv("MYPYPATH", before)

    output = stubtest_output(["stubbed_demo"], typings)

    # mypy calls it a stub "argument" up to some version and a stub "parameter" after
    assert re.search(
        r'stubbed_demo\.add is inconsistent, stub (argument|parameter) "other"', output
    )
    assert os.environ.get("MYPYPATH") == before


def _objects_left_by_comparing(typings: Path, result: "Queue[int]") -> None:
    before = len(gc.get_objects())
    stubtest_output(["stubbed_demo"], typings)
    gc.collect()
    result.put(len(gc.get_objects()) - before)


def test_comparing_stubs_leaves_mypys_model_of_the_libraries_out_of_the_asking_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """About two million objects: in the test run they slowed every later garbage collection."""
    typings = _demo_library(tmp_path, monkeypatch)
    context = mp.get_context("spawn")  # a fresh interpreter, unaffected by other tests' imports
    result: Queue[int] = context.Queue()
    process = context.Process(target=_objects_left_by_comparing, args=(typings, result))
    process.start()
    left = result.get(timeout=120)
    process.join(timeout=30)

    assert left < 5_000


def test_a_stubtest_that_does_not_answer_in_time_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    typings = _demo_library(tmp_path, monkeypatch)

    with pytest.raises(TimeoutError, match=r"stubtest gave no report within 0\.01 s"):
        stubtest_output(["stubbed_demo"], typings, timeout_s=0.01)

    assert mp.active_children() == []


def test_a_stubtest_that_ends_without_a_report_says_so(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"stubtest ended \(exit code 2\) without a report"):
        stubtest_output(["--no-such-option"], tmp_path)


def test_the_stubs_of_the_repository_match_the_installed_libraries() -> None:
    assert stubs(Path(__file__).resolve().parents[1]) == []


def test_the_domain_layer_may_import_the_standard_library_and_pydantic_only() -> None:
    allowed = "import json\nfrom pydantic import BaseModel\nfrom pyscribe.domain import x\n"
    rejected = "import numpy as np\nimport platformdirs.unix\nfrom json import loads\n"
    sources = {"src/pyscribe/domain/ok.py": allowed, "src/pyscribe/domain/bad.py": rejected}

    why = "which the domain layer may not use; it takes the standard library and pydantic only."
    move = "Move the code that needs it to a layer above."
    assert domain_imports(sources) == [
        f"src/pyscribe/domain/bad.py imports numpy, {why} {move}",
        f"src/pyscribe/domain/bad.py imports platformdirs, {why} {move}",
    ]


def test_the_domain_of_a_repository_is_read_from_its_folder(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        {
            "src/pyscribe/domain/a.py": "import httpx2\n",
            "src/pyscribe/ui/b.py": "import nicegui\n",
        },
    )

    [problem] = domain(root)
    assert "domain/a.py imports httpx2" in problem
