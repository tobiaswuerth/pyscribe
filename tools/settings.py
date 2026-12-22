import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.files import Toml, files_under, toml_list, toml_table, toml_tables, toml_value

ALLOWED_PER_FILE_IGNORES: Mapping[str, frozenset[str]] = {
    "tests/**": frozenset({"S101", "PLR2004", "SLF001", "INP001"}),
    "scripts/**": frozenset({"INP001", "T201"}),
    "hardware/**": frozenset({"INP001", "T201"}),
    "typings/**": frozenset({"N816", "A002"}),
}
KNOWN_SETTINGS: Mapping[tuple[str, ...], frozenset[str]] = {
    ("coverage",): frozenset({"run", "report"}),
    ("coverage", "run"): frozenset({"branch", "source", "concurrency", "parallel", "patch"}),
    ("coverage", "report"): frozenset({"fail_under", "precision", "show_missing", "skip_covered"}),
    ("ruff",): frozenset({"line-length", "target-version", "lint"}),
    ("ruff", "lint"): frozenset(
        {
            "select",
            "ignore",
            "mccabe",
            "pylint",
            "flake8-type-checking",
            "flake8-tidy-imports",
            "per-file-ignores",
            "extend-per-file-ignores",
        }
    ),
    ("vulture",): frozenset({"paths", "min_confidence", "ignore_names", "ignore_decorators"}),
    ("complexipy",): frozenset({"paths", "max-complexity-allowed", "failed", "plain"}),
    ("codespell",): frozenset({"skip", "ignore-words-list"}),
    ("importlinter",): frozenset({"root_package", "include_external_packages", "contracts"}),
    ("pytest", "ini_options"): frozenset(
        {
            "testpaths",
            "pythonpath",
            "addopts",
            "strict",
            "asyncio_mode",
            "asyncio_default_fixture_loop_scope",
            "timeout",
            "faulthandler_timeout",
            "filterwarnings",
        }
    ),
}
ADDOPTS = "-q"
REQUIRED_SETTINGS: Mapping[tuple[str, ...], object] = {
    ("coverage", "report", "fail_under"): 100,
    ("coverage", "report", "precision"): 2,
    ("coverage", "run", "branch"): True,
    ("coverage", "run", "source"): ["pyscribe", "tools", "scripts", "hardware", "noxfile"],
    ("mypy", "strict"): True,
    ("mypy", "warn_unreachable"): True,
    ("mypy", "disallow_any_explicit"): True,
    ("mypy", "disallow_any_unimported"): True,
    ("mypy", "disallow_any_generics"): True,
    ("mypy", "plugins"): ["pydantic.mypy"],
    ("pydantic-mypy", "init_forbid_extra"): True,
    ("pydantic-mypy", "init_typed"): True,
    ("pydantic-mypy", "warn_required_dynamic_aliases"): True,
    ("ruff", "lint", "select"): ["ALL"],
    ("ruff", "lint", "mccabe", "max-complexity"): 10,
    ("ruff", "lint", "pylint", "max-args"): 5,
    ("ruff", "lint", "pylint", "max-statements"): 50,
    ("complexipy", "max-complexity-allowed"): 15,
    ("complexipy", "paths"): ["src", "tools", "scripts", "hardware", "tests", "noxfile.py"],
    ("pytest", "ini_options", "testpaths"): ["tests"],
    ("pytest", "ini_options", "timeout"): 30,
    ("pytest", "ini_options", "faulthandler_timeout"): 25,
    ("pytest", "ini_options", "strict"): True,
    ("pytest", "ini_options", "addopts"): ADDOPTS,
    ("mypy", "files"): ["src", "tests", "scripts", "hardware", "tools", "noxfile.py"],
    ("mypy", "mypy_path"): ["typings", "scripts", "hardware"],
    ("vulture", "paths"): ["src", "tests", "tools", "scripts", "hardware", "noxfile.py"],
    ("vulture", "min_confidence"): 60,
}
_FILTER = (
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning:sounddevice"
)
_ERROR_CODES = frozenset(
    {
        "ignore-without-code",
        "redundant-expr",
        "truthy-bool",
        "possibly-undefined",
        "redundant-self",
        "truthy-iterable",
        "unused-awaitable",
        "explicit-override",
        "mutable-override",
        "exhaustive-match",
        "deprecated",
        "unimported-reveal",
        "narrowed-type-not-subtype",
    }
)
ALLOWED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("ruff", "lint", "ignore"): frozenset({"COM812", "CPY001", "D1", "D203", "D213"}),
    ("mypy", "enable_error_code"): _ERROR_CODES,
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error", _FILTER}),
    ("vulture", "ignore_names"): frozenset(
        {"model_config", "cls", "pytest_*", "pytestmark", "numframes", "samplerate", "blocksize"}
    ),
    ("vulture", "ignore_decorators"): frozenset(
        {"@field_validator", "@model_validator", "@pytest.fixture", "@nox.session"}
    ),
}
REQUIRED_CONTRACTS = frozenset(
    {
        "Layers point inward",
        "The window's behaviour is apart from how NiceGUI draws it",
        "The window's behaviour needs no UI toolkit",
        "The window's behaviour knows nothing of how it is shown",
        "No import cycles, at any level of the package",
        "PyTorch is imported in its one module",
        "The Whisper libraries are imported by its adapter alone",
        "pyannote is imported by its adapter alone",
        "onnx-asr is imported by its adapter alone",
        "The Hugging Face Hub library is imported by the hub module alone",
        "PyAudioWPatch is imported by the WASAPI backend alone",
        "soundcard is imported by the PulseAudio backend alone",
        "catap is imported by the Core Audio tap backend alone",
        "rapidfuzz is imported by the search alone",
        "The web server libraries are imported by the worker's server alone",
        "pywebview is imported by the native window alone",
        "Starlette is imported by the request checks of the window alone",
        "Heavy ML libraries stay inside the engine adapters",
    }
)
REQUIRED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("mypy", "enable_error_code"): _ERROR_CODES,
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error"}),
}
TIGHTENING_MYPY_FLAGS = frozenset(
    {"strict", "strict_equality", "strict_bytes", "extra_checks", "local_partial_types"}
)
"""With the disallow_, warn_ and check_ flags, what tightens type checking when it is true; every
other setting may loosen it (strict_optional, implicit_reexport, always_true, platform, ...)."""
PROJECT_MYPY_KEYS = frozenset({"files", "mypy_path", "plugins", "enable_error_code", "overrides"})
"""Set for the whole project only, and pinned above."""
_TIGHTEN = "fix the code instead, or ask to add a setting that tightens it to tools/settings.py."
OVERRIDING_CONFIGS = frozenset(
    {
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
    }
)
"""Read before pyproject.toml, or instead of it for the folder they sit in."""
CONFIG_SUFFIXES = frozenset({"", ".ini", ".cfg", ".toml"})


def _entries(tool: Toml, path: Sequence[str]) -> set[str]:
    return {str(entry) for entry in toml_list(tool, path)}


def _where(path: Sequence[str]) -> str:
    return f"[tool.{'.'.join(path[:-1])}] {path[-1]}"


def _tightens(key: str, value: object) -> bool:
    return value is True and (
        key in TIGHTENING_MYPY_FLAGS or key.startswith(("disallow_", "warn_", "check_"))
    )


def _loosening_mypy_keys(section: Toml, pinned: frozenset[str]) -> list[str]:
    return sorted(
        key for key, value in section.items() if key not in pinned and not _tightens(key, value)
    )


def _overriding_configs(root: Path) -> list[str]:
    found = [
        path.relative_to(root).as_posix()
        for path in files_under(root, CONFIG_SUFFIXES)
        if path.name in OVERRIDING_CONFIGS
        or (path.name == "pyproject.toml" and path.parent != root)
    ]
    return [
        f"{name}: the checks of the gate read it before or instead of pyproject.toml; keep their "
        "settings in pyproject.toml, where tools/settings.py checks them."
        for name in found
    ]


def _pinned_settings(tool: Toml) -> list[str]:
    problems = [
        f"pyproject.toml: {_where(path)} must be {wanted!r}; the gate is not loosened to get green."
        for path, wanted in REQUIRED_SETTINGS.items()
        if toml_value(tool, path) != wanted
    ]
    for path, allowed in ALLOWED_ENTRIES.items():
        extra = sorted(_entries(tool, path) - allowed)
        if extra:
            problems.append(
                f"pyproject.toml: {_where(path)} lists {', '.join(extra)}; fix the code instead, "
                "or ask to add it to ALLOWED_ENTRIES in tools/settings.py."
            )
    for path, required in REQUIRED_ENTRIES.items():
        if missing := sorted(required - _entries(tool, path)):
            problems.append(f"pyproject.toml: {_where(path)} must list {', '.join(missing)}.")
    return problems


def _loosened_contracts(tool: Toml) -> list[str]:
    contracts = toml_tables(tool, ("importlinter", "contracts"))
    names = {str(contract.get("name")) for contract in contracts}
    problems = [
        f"pyproject.toml: the import contract {name!r} is gone; fix the imports instead."
        for name in sorted(REQUIRED_CONTRACTS - names)
    ]
    problems += [
        f"pyproject.toml: the import contract {contract.get('name')!r} ignores imports; "
        "fix the imports instead."
        for contract in contracts
        if "ignore_imports" in contract
    ]
    return problems


def loosened_settings(config: Toml) -> list[str]:
    tool = toml_table(config, ("tool",))
    problems = _pinned_settings(tool) + _loosened_contracts(tool)
    problems += [
        f"pyproject.toml: [tool.{'.'.join(path)}] {key} may take code or rules out of the "
        "check; fix the code instead, or ask to add it to KNOWN_SETTINGS in tools/settings.py."
        for path, known in KNOWN_SETTINGS.items()
        for key in sorted(toml_table(tool, path).keys() - known)
    ]
    mypy = toml_table(tool, ("mypy",))
    problems += [
        f"pyproject.toml: [tool.mypy] {key} may loosen type checking; {_TIGHTEN}"
        for key in _loosening_mypy_keys(mypy, PROJECT_MYPY_KEYS)
    ]
    problems += [
        f"pyproject.toml: [[tool.mypy.overrides]] for {override.get('module')} sets {key}, "
        f"which may loosen type checking; {_TIGHTEN}"
        for override in toml_tables(mypy, ("overrides",))
        for key in _loosening_mypy_keys(override, frozenset({"module"}))
    ]
    for key in ("per-file-ignores", "extend-per-file-ignores"):
        for glob in toml_table(tool, ("ruff", "lint", key)):
            codes = _entries(tool, ("ruff", "lint", key, glob))
            extra = sorted(codes - ALLOWED_PER_FILE_IGNORES.get(glob, frozenset()))
            if extra:
                problems.append(
                    f'pyproject.toml: [tool.ruff.lint.{key}] "{glob}" ignores {", ".join(extra)}; '
                    "fix the code instead, or ask to add it to ALLOWED_PER_FILE_IGNORES in "
                    "tools/settings.py."
                )
    return problems


def settings(root: Path) -> list[str]:
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return loosened_settings(config) + _overriding_configs(root)
