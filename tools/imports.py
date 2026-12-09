"""Every library the package imports is declared, and the domain layer imports almost none."""

import ast
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path, PurePath

from tools.files import PACKAGE, Toml, python_files, read_sources, toml_list, toml_table

IMPORT_NAMES = {
    "webview": "pywebview",
    "pyannote": "pyannote-audio",
    "onnx_asr": "onnx-asr",
    "multipart": "python-multipart",
}
"""Distributions whose import name is not their name with dashes for underscores."""
PACKAGE_DEPENDENCIES = "[project] dependencies"
DEVELOPMENT_DEPENDENCIES = "a group in [dependency-groups]"
BESIDE_THE_PACKAGE = ("tests", "tools", "scripts", "hardware", "noxfile.py")
"""The code that is not shipped: it may use the development groups as well."""
DOMAIN_ALLOWED = frozenset(
    {
        "pydantic",
        *("bisect", "collections", "dataclasses", "datetime", "enum", "fractions", "functools"),
        *("itertools", "json", "math", "operator", "re", "statistics", "string", "typing"),
        "unicodedata",
    }
)
"""What pyscribe.domain may import: pydantic and parts of the standard library that do no I/O."""
DOMAIN_PURE_NAMES: Mapping[str, frozenset[str]] = {
    "pathlib": frozenset({"PurePath", "PurePosixPath", "PureWindowsPath"}),
}
"""Modules that do I/O too, of which the domain layer may import the pure names alone."""
DOMAIN_IO_CALLS = frozenset({"open", "print", "input"})
"""Built-in functions that read or write files or the console."""


def _distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    """Return the normalised distribution name of a requirement, without extras or markers."""
    return _distribution(re.split(r"[\s\[<>=!~;@(]", requirement)[0])


def declared_dependencies(config: Toml) -> set[str]:
    """Return the normalised names of [project] dependencies, without extras and markers."""
    requirements = toml_list(config, ("project", "dependencies"))
    return {_requirement_name(str(requirement)) for requirement in requirements}


def _imported_modules(source: str) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def undeclared_imports(
    sources: Mapping[str, str], declared: set[str], where: str = PACKAGE_DEPENDENCIES
) -> list[str]:
    """Name the libraries the sources import that `declared` lacks; `where` says where to add."""
    users: defaultdict[str, list[str]] = defaultdict(list)
    for name, source in sorted(sources.items()):
        for module in _imported_modules(source) - sys.stdlib_module_names - {PACKAGE}:
            distribution = IMPORT_NAMES.get(module, _distribution(module))
            if distribution not in declared:
                users[distribution].append(name)
    return [
        f"{distribution} is imported in {', '.join(files)} but not declared; add "
        f"'{distribution}' to {where} in pyproject.toml."
        for distribution, files in sorted(users.items())
    ]


def _group_dependencies(config: Toml) -> set[str]:
    """Return the normalised names in every dependency group, without extras or markers."""
    return {
        _requirement_name(requirement)
        for group in toml_table(config, ("dependency-groups",))
        for requirement in toml_list(config, ("dependency-groups", group))
        if isinstance(requirement, str)
    }


def dependencies(root: Path) -> list[str]:
    """Check the package against [project] dependencies, the code beside it against the groups.

    The code beside the package imports its own modules by name too; they are no library.
    """
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    declared = declared_dependencies(config)
    beside = read_sources(root, BESIDE_THE_PACKAGE)
    own = {
        _distribution(part) for name in beside for part in (PurePath(name).stem, name.split("/")[0])
    }
    return undeclared_imports(
        read_sources(root, [f"src/{PACKAGE}"]), declared
    ) + undeclared_imports(
        beside, declared | _group_dependencies(config) | own, DEVELOPMENT_DEPENDENCIES
    )


def _impure_imports(tree: ast.Module) -> set[str]:
    """Name what the module imports beyond pydantic and the pure standard library."""
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            top = node.module.split(".")[0]
            pure = DOMAIN_PURE_NAMES.get(top)
            if pure is None:
                found.add(top)
            else:
                found |= {f"{top}.{a.name}" for a in node.names if a.name not in pure}
    return found - DOMAIN_ALLOWED - {PACKAGE}


def _io_calls(tree: ast.Module) -> set[str]:
    return {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in DOMAIN_IO_CALLS
    }


def domain_imports(sources: Mapping[str, str]) -> list[str]:
    """Name every import of the domain layer that may do I/O or is a library besides pydantic.

    Calls of the built-in functions that do I/O are named too: the domain layer does none.
    """
    move = "Move the code that needs it to a layer above."
    problems: list[str] = []
    for name, source in sorted(sources.items()):
        tree = ast.parse(source)
        problems += [
            f"{name} imports {module}, which the domain layer may not use: it does no I/O and "
            f"takes pydantic and the pure parts of the standard library only. {move}"
            for module in sorted(_impure_imports(tree))
        ]
        problems += [
            f"{name} calls {call}(), which does I/O; the domain layer does none. {move}"
            for call in sorted(_io_calls(tree))
        ]
    return problems


def domain(root: Path) -> list[str]:
    folder = root / "src" / PACKAGE / "domain"
    sources = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in python_files(folder)
        if p.suffix == ".py"
    }
    return domain_imports(sources)
