import copy
from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.settings import (
    ALLOWED_ENTRIES,
    ALLOWED_PER_FILE_IGNORES,
    REQUIRED_CONTRACTS,
    REQUIRED_ENTRIES,
    REQUIRED_SETTINGS,
    loosened_settings,
    settings,
)

Config = dict[str, object]


def _table(config: Config, path: tuple[str, ...]) -> Config:
    table = config
    for key in path:
        inner = table.setdefault(key, {})
        assert isinstance(inner, dict)
        table = inner
    return table


def _set(tool: Config, path: tuple[str, ...], value: object) -> None:
    _table(tool, path[:-1])[path[-1]] = value


def _gate() -> Config:
    tool: Config = {}
    for path, wanted in REQUIRED_SETTINGS.items():
        _set(tool, path, copy.deepcopy(wanted))
    for path, required in REQUIRED_ENTRIES.items():
        _set(tool, path, sorted(required))
    _set(tool, ("importlinter", "contracts"), [{"name": n} for n in sorted(REQUIRED_CONTRACTS)])
    return {"tool": tool}


def _with(path: tuple[str, ...], value: object) -> Config:
    config = _gate()
    _set(_table(config, ("tool",)), path, value)
    return config


def _where(path: tuple[str, ...]) -> str:
    return f"[tool.{'.'.join(path[:-1])}] {path[-1]}"


def test_settings_that_stay_as_pinned_pass() -> None:
    config = _gate()
    assert loosened_settings(config) == []
    pinned = {glob: sorted(codes) for glob, codes in ALLOWED_PER_FILE_IGNORES.items()}
    _table(config, ("tool", "ruff", "lint"))["per-file-ignores"] = pinned
    for path, allowed in ALLOWED_ENTRIES.items():
        _set(_table(config, ("tool",)), path, sorted(allowed))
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
        (("mypy", "disallow_any_explicit"), False),
        (("mypy", "disallow_any_unimported"), False),
        (("mypy", "disallow_any_generics"), False),
        (("mypy", "plugins"), []),
        (("pydantic-mypy", "init_forbid_extra"), False),
        (("pydantic-mypy", "init_typed"), False),
        (("pydantic-mypy", "warn_required_dynamic_aliases"), False),
        (("ruff", "lint", "select"), ["E", "F"]),
        (("ruff", "lint", "mccabe", "max-complexity"), 30),
        (("ruff", "lint", "pylint", "max-args"), 9),
        (("ruff", "lint", "pylint", "max-statements"), 200),
        (("pytest", "ini_options", "timeout"), 0),
        (("pytest", "ini_options", "timeout"), 600),
        (("pytest", "ini_options", "faulthandler_timeout"), 0),
        (("pytest", "ini_options", "faulthandler_timeout"), 30),
        (("pytest", "ini_options", "addopts"), "-q --deselect tests/test_a.py"),
        (("pytest", "ini_options", "strict"), False),
        (("pytest", "ini_options", "testpaths"), ["tests/models"]),
        (("complexipy", "max-complexity-allowed"), 40),
        (("complexipy", "paths"), ["src"]),
        (("mypy", "files"), ["src"]),
        (("mypy", "mypy_path"), ["typings", "loose_stubs"]),
        (("vulture", "paths"), ["src"]),
        (("vulture", "min_confidence"), 100),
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
    del _table(config, ("tool", "coverage", "report"))["fail_under"]

    assert len(loosened_settings(config)) == 1
    assert len(loosened_settings({})) == len(REQUIRED_SETTINGS) + len(REQUIRED_ENTRIES) + len(
        REQUIRED_CONTRACTS
    )


@pytest.mark.parametrize(
    ("path", "entry"),
    [
        (("ruff", "lint", "ignore"), "E501"),
        (("pytest", "ini_options", "filterwarnings"), "ignore"),
        (("mypy", "enable_error_code"), "no-any-return"),
        (("vulture", "ignore_names"), "*Backend"),
        (("vulture", "ignore_decorators"), "@app.get"),
    ],
)
def test_an_entry_beyond_the_allowed_ones_is_rejected(path: tuple[str, ...], entry: str) -> None:
    entries = sorted(REQUIRED_ENTRIES.get(path, frozenset()) | {entry})

    expected = (
        f"pyproject.toml: {_where(path)} lists {entry}; fix the code instead, "
        "or ask to add it to ALLOWED_ENTRIES in tools/settings.py."
    )
    assert loosened_settings(_with(path, entries)) == [expected]


@pytest.mark.parametrize(
    ("path", "entry"),
    [
        (("mypy", "enable_error_code"), "truthy-bool"),
        (("mypy", "enable_error_code"), "explicit-override"),
        (("mypy", "enable_error_code"), "unused-awaitable"),
        (("pytest", "ini_options", "filterwarnings"), "error"),
    ],
)
def test_an_entry_that_must_stay_cannot_be_dropped(path: tuple[str, ...], entry: str) -> None:
    [problem] = loosened_settings(_with(path, []))

    assert problem.startswith(f"pyproject.toml: {_where(path)} must list ")
    assert entry in problem


@pytest.mark.parametrize(
    ("path", "key"),
    [
        (("coverage",), "paths"),
        (("coverage", "run"), "omit"),
        (("coverage", "run"), "include"),
        (("coverage", "report"), "omit"),
        (("coverage", "report"), "include"),
        (("coverage", "report"), "exclude_lines"),
        (("coverage", "report"), "exclude_also"),
        (("coverage", "report"), "partial_branches"),
        (("coverage", "report"), "partial_also"),
        (("coverage", "report"), "ignore_errors"),
        (("ruff",), "exclude"),
        (("ruff",), "extend-exclude"),
        (("ruff", "lint"), "exclude"),
        (("ruff", "lint"), "extend-ignore"),
        (("vulture",), "exclude"),
        (("complexipy",), "exclude"),
        (("complexipy",), "snapshot-ignore"),
        (("codespell",), "exclude-file"),
        (("importlinter",), "exclude_type_checking_imports"),
        (("pytest", "ini_options"), "norecursedirs"),
    ],
)
def test_a_setting_the_gate_does_not_know_is_rejected(path: tuple[str, ...], key: str) -> None:
    config = _with((*path, key), ["x"])

    assert loosened_settings(config) == [
        (
            f"pyproject.toml: [tool.{'.'.join(path)}] {key} may take code or rules out of the "
            "check; fix the code instead, or ask to add it to KNOWN_SETTINGS in tools/settings.py."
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
        ("ignore_missing_imports", True),
        ("follow_imports", "skip"),
        ("follow_imports", "silent"),
        ("follow_imports", "error"),
        ("exclude", ["tools"]),
        ("exclude", "tools"),
        ("follow_imports", "normal"),
        ("strict_optional", False),
        ("strict_equality", False),
        ("extra_checks", False),
        ("implicit_reexport", True),
        ("no_implicit_reexport", False),
        ("implicit_optional", True),
        ("always_true", ["TYPE_CHECKING_ONLY"]),
        ("python_version", "3.13"),
        ("platform", "linux"),
        ("untyped_calls_exclude", ["a"]),
        ("follow_untyped_imports", True),
    ],
)
def test_mypy_that_stops_reporting_errors_is_rejected(key: str, value: object) -> None:
    config = _gate()
    mypy = _table(config, ("tool", "mypy"))
    mypy[key] = value
    mypy["overrides"] = [
        {
            "module": "a",
            "disallow_any_generics": True,
            "warn_return_any": True,
            "check_untyped_defs": True,
            "strict_equality": True,
            "strict_bytes": True,
            "extra_checks": True,
            "local_partial_types": True,
        },
        {"module": ["b", "c"], key: value},
    ]

    fix = "fix the code instead, or ask to add a setting that tightens it to tools/settings.py."
    assert loosened_settings(config) == [
        f"pyproject.toml: [tool.mypy] {key} may loosen type checking; {fix}",
        (
            f"pyproject.toml: [[tool.mypy.overrides]] for ['b', 'c'] sets {key}, which may "
            f"loosen type checking; {fix}"
        ),
    ]


@pytest.mark.parametrize("key", ["files", "mypy_path", "plugins", "enable_error_code"])
def test_an_override_cannot_set_what_only_the_whole_project_sets(key: str) -> None:
    config = _gate()
    _table(config, ("tool", "mypy"))["overrides"] = [{"module": "a", key: ["x"]}]

    assert loosened_settings(config) == [
        (
            f"pyproject.toml: [[tool.mypy.overrides]] for a sets {key}, which may loosen type "
            "checking; fix the code instead, or ask to add a setting that tightens it to "
            "tools/settings.py."
        )
    ]


@pytest.mark.parametrize(
    "name",
    [
        "mypy.ini",
        ".mypy.ini",
        "setup.cfg",
        "tox.ini",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "ruff.toml",
        ".ruff.toml",
        ".coveragerc",
        ".coveragerc.toml",
        "complexipy.toml",
        ".complexipy.toml",
        ".codespellrc",
        ".importlinter",
        "tests/ruff.toml",
        "tests/pyproject.toml",
        "src/pyscribe/pytest.ini",
    ],
)
def test_a_configuration_file_the_tools_read_before_pyproject_is_rejected(
    tmp_path: Path, name: str
) -> None:
    real = Path(__file__).resolve().parents[1] / "pyproject.toml"
    root = write_repo(
        tmp_path, {"pyproject.toml": real.read_text(encoding="utf-8"), name: "[mypy]\n"}
    )

    assert settings(root) == [
        (
            f"{name}: the checks of the gate read it before or instead of pyproject.toml; keep "
            "their settings in pyproject.toml, where tools/settings.py checks them."
        )
    ]


@pytest.mark.parametrize("key", ["per-file-ignores", "extend-per-file-ignores"])
def test_ruff_ignores_beyond_the_pinned_set_are_rejected(key: str) -> None:
    ignores = {
        "tests/**": ["S101", "ANN001"],
        "src/**": ["T201", "E501", "B008", "ANN001"],
        "scripts/**": ["T201"],
    }
    config = _with(("ruff", "lint", key), ignores)

    fix = "fix the code instead, or ask to add it to ALLOWED_PER_FILE_IGNORES in tools/settings.py."
    start = f"pyproject.toml: [tool.ruff.lint.{key}]"
    assert loosened_settings(config) == [
        f'{start} "tests/**" ignores ANN001; {fix}',
        f'{start} "src/**" ignores ANN001, B008, E501, T201; {fix}',
    ]


def test_settings_of_a_repository_are_read_from_its_pyproject(tmp_path: Path) -> None:
    real = Path(__file__).resolve().parents[1] / "pyproject.toml"
    root = write_repo(tmp_path, {"pyproject.toml": ""})
    assert len(settings(root)) == (
        len(REQUIRED_SETTINGS) + len(REQUIRED_ENTRIES) + len(REQUIRED_CONTRACTS)
    )

    (root / "pyproject.toml").write_text(real.read_text(encoding="utf-8"), encoding="utf-8")
    assert settings(root) == []


def test_an_import_contract_that_is_dropped_or_ignores_imports_is_rejected() -> None:
    config = _gate()
    contracts = _table(config, ("tool", "importlinter"))["contracts"]
    assert isinstance(contracts, list)
    dropped = contracts.pop()
    contracts[0]["ignore_imports"] = ["pyscribe.domain.* -> pyscribe.storage.*"]

    gone = f"the import contract {dropped['name']!r} is gone; fix the imports instead."
    ignoring = (
        f"the import contract {contracts[0]['name']!r} ignores imports; fix the imports instead."
    )
    assert loosened_settings(config) == [f"pyproject.toml: {gone}", f"pyproject.toml: {ignoring}"]
