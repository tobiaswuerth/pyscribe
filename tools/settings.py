"""No setting of coverage, mypy, ruff or pytest is loosened to get the gate green."""

import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from tools.files import Toml, toml_list, toml_table, toml_tables, toml_value

ALLOWED_PER_FILE_IGNORES: Mapping[str, frozenset[str]] = {
    "tests/**": frozenset({"S101", "PLR2004", "SLF001", "INP001"}),
    "scripts/**": frozenset({"INP001", "T201"}),
    "hardware/**": frozenset({"INP001", "T201"}),
    "typings/**": frozenset({"N816", "A002"}),
}
"""The ruff rules pyproject.toml may switch off per file, and where; changing it needs the owner."""
HIDING_COVERAGE = {
    "run": ("omit", "include"),
    "report": ("omit", "include", "exclude_lines", "exclude_also", "partial_branches"),
}
"""Coverage settings that take code out of the measurement."""
ADDOPTS = "-q"
REQUIRED_SETTINGS: Mapping[tuple[str, ...], object] = {
    ("coverage", "report", "fail_under"): 100,
    ("coverage", "report", "precision"): 2,
    ("coverage", "run", "branch"): True,
    ("coverage", "run", "source"): ["pyscribe", "tools", "scripts"],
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
    ("pytest", "ini_options", "timeout"): 30,
    ("pytest", "ini_options", "strict"): True,
    ("pytest", "ini_options", "addopts"): ADDOPTS,
}
"""The gate's settings with the one value each may have; changing one needs the owner."""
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
"""The mypy error codes beyond strict that the gate turns on, all of them."""
ALLOWED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("ruff", "lint", "ignore"): frozenset({"COM812", "CPY001", "D1", "D203", "D213"}),
    ("mypy", "enable_error_code"): _ERROR_CODES,
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error", _FILTER}),
    ("vulture", "ignore_names"): frozenset(
        {"model_config", "cls", "pytest_*", "pytestmark", "numframes", "samplerate", "blocksize"}
    ),
}
"""The entries the gate's lists may hold; adding an entry needs the owner, dropping one does not."""
REQUIRED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("mypy", "enable_error_code"): _ERROR_CODES,
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error"}),
}
"""Entries that must stay in a list."""
EXCLUDING_KEYS: Mapping[tuple[str, ...], tuple[str, ...]] = {
    ("ruff",): ("exclude", "extend-exclude"),
    ("ruff", "lint"): ("exclude", "extend-ignore"),
}
"""Ruff settings that take files or rules out of the linting."""


def _entries(tool: Toml, path: Sequence[str]) -> set[str]:
    return {str(entry) for entry in toml_list(tool, path)}


def _where(path: Sequence[str]) -> str:
    return f"[tool.{'.'.join(path[:-1])}] {path[-1]}"


def _loosening_mypy_keys(section: Toml) -> list[str]:
    return sorted(
        key
        for key, value in section.items()
        if (key in {"ignore_errors", "disable_error_code"} and value)
        or (key.startswith("allow_") and value)
        or (key.startswith(("disallow_", "warn_", "check_")) and value is False)
    )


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


def loosened_settings(config: Toml) -> list[str]:
    """Name every setting that hides code from coverage or silences type or lint errors."""
    tool = toml_table(config, ("tool",))
    problems = _pinned_settings(tool)
    problems += [
        f"pyproject.toml: [tool.coverage.{section}] {key} hides code from coverage; "
        "test the code instead."
        for section, keys in HIDING_COVERAGE.items()
        for key in keys
        if key in toml_table(tool, ("coverage", section))
    ]
    mypy = toml_table(tool, ("mypy",))
    problems += [
        f"pyproject.toml: [tool.mypy] {key} loosens type checking; fix the code instead."
        for key in _loosening_mypy_keys(mypy)
    ]
    problems += [
        f"pyproject.toml: [[tool.mypy.overrides]] for {override.get('module')} sets {key}, "
        "which loosens type checking; fix the code instead."
        for override in toml_tables(mypy, ("overrides",))
        for key in _loosening_mypy_keys(override)
    ]
    problems += [
        f"pyproject.toml: [tool.{'.'.join(path)}] {key} takes code or rules out of the "
        "linting; fix the code instead."
        for path, keys in EXCLUDING_KEYS.items()
        for key in keys
        if key in toml_table(tool, path)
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
    return loosened_settings(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")))
