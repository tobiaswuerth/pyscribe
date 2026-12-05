"""Repository checks that keep suppressions, settings, duplicates and dependencies honest."""

import ast
import copy
import re
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe"
SKIPPED = {"__pycache__", "recordings", "build", "dist"}
"""Folders never checked, besides hidden ones (.venv, .git, .nox, caches)."""
SUPPRESSION = re.compile(
    r"#\s*(?P<keyword>(?:ruff:\s*|flake8:\s*)?noqa|type:\s*ignore|pyright:\s*[a-z]+"
    r"|pragma:?\s*no\s*(?:cover|branch)|mypy:\s*[a-z][a-z-]*|fmt:\s*(?:off|skip)|nosec)\b"
    r"(?P<detail>:\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*|\[[^\]]*\])?",
    re.IGNORECASE,
)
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
ADDOPTS = "-q --strict-markers -m 'not audio_devices and not models'"
REQUIRED_SETTINGS: Mapping[tuple[str, ...], object] = {
    ("coverage", "report", "fail_under"): 100,
    ("coverage", "report", "precision"): 2,
    ("coverage", "run", "branch"): True,
    ("coverage", "run", "source"): ["pyscribe", "tools", "scripts"],
    ("mypy", "strict"): True,
    ("mypy", "warn_unreachable"): True,
    ("ruff", "lint", "select"): ["ALL"],
    ("pytest", "ini_options", "timeout"): 30,
    ("pytest", "ini_options", "addopts"): ADDOPTS,
}
"""The gate's settings with the one value each may have; changing one needs the owner."""
_FILTER = (
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning:sounddevice"
)
ALLOWED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("ruff", "lint", "ignore"): frozenset({"COM812", "CPY001", "D1", "D203", "D213", "TD", "FIX"}),
    ("mypy", "enable_error_code"): frozenset(
        {"ignore-without-code", "redundant-expr", "truthy-bool"}
    ),
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error", _FILTER}),
    ("vulture", "ignore_names"): frozenset(
        {"model_config", "cls", "pytest_*", "pytestmark", "numframes", "samplerate", "blocksize"}
    ),
}
"""The entries the gate's lists may hold; adding an entry needs the owner, dropping one does not."""
REQUIRED_ENTRIES: Mapping[tuple[str, ...], frozenset[str]] = {
    ("mypy", "enable_error_code"): frozenset(
        {"ignore-without-code", "redundant-expr", "truthy-bool"}
    ),
    ("pytest", "ini_options", "filterwarnings"): frozenset({"error"}),
}
"""Entries that must stay in a list."""
EXCLUDING_KEYS: Mapping[tuple[str, ...], tuple[str, ...]] = {
    ("ruff",): ("exclude", "extend-exclude"),
    ("ruff", "lint"): ("exclude", "extend-ignore"),
}
"""Ruff settings that take files or rules out of the linting."""
TWIN_MIN_STATEMENTS = 3
"""Shorter bodies (a return, a delegation) may repeat; longer ones belong in one function."""
IMPORT_NAMES = {
    "webview": "pywebview",
    "pyannote": "pyannote-audio",
    "onnx_asr": "onnx-asr",
    "multipart": "python-multipart",
}
"""Distributions whose import name is not their name with dashes for underscores."""
DOMAIN_ALLOWED = frozenset({"pydantic"})
"""The only libraries besides the standard library that pyscribe.domain may import."""
WHEEL_PREFIXES = ("pyscribe/", "pyscribe_app-")
WHEEL_REQUIRED = "pyscribe/py.typed"

Check = Callable[[Path], list[str]]
Toml = Mapping[str, Any]


def python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for folder, subfolders, files in root.walk():
        subfolders[:] = sorted(d for d in subfolders if not d.startswith(".") and d not in SKIPPED)
        found += [folder / f for f in sorted(files) if f.endswith((".py", ".pyi"))]
    return found


def _suppression_code(match: re.Match[str]) -> str:
    """Spell a suppression one way whatever its case and spacing, as the allowlist does."""
    keyword = " ".join(match["keyword"].lower().split())
    keyword = re.sub(r"^pragma:?\s*no\s*", "pragma: no ", keyword)
    detail = " ".join((match["detail"] or "").split())
    return keyword + (detail.upper() if ":" in detail else detail)


def found_suppressions(root: Path, files: Iterable[Path]) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            for match in SUPPRESSION.finditer(line):
                found[(path.relative_to(root).as_posix(), _suppression_code(match))] += 1
    return found


def allowed_suppressions(text: str) -> Counter[tuple[str, str]]:
    allowed: Counter[tuple[str, str]] = Counter()
    for entry in tomllib.loads(text).get("allowed", []):
        if not str(entry.get("reason", "")).strip():
            msg = f"{entry.get('path')}: give each allowed suppression a reason."
            raise ValueError(msg)
        allowed[(entry["path"], entry["code"])] += int(entry.get("count", 1))
    return allowed


def compare_suppressions(
    found: Mapping[tuple[str, str], int], allowed: Mapping[tuple[str, str], int]
) -> list[str]:
    problems = [
        f"{path}: '{code}' x{count} is not justified in tools/allowed_suppressions.toml; fix the "
        "cause instead, or ask for the suppression and list it there with its reason."
        for (path, code), count in sorted(found.items())
        if count > allowed.get((path, code), 0)
    ]
    problems += [
        f"tools/allowed_suppressions.toml: {path} has {found.get((path, code), 0)} of "
        f"'{code}', not {count}; update the entry."
        for (path, code), count in sorted(allowed.items())
        if found.get((path, code), 0) < count
    ]
    return problems


def suppressions(root: Path) -> list[str]:
    return compare_suppressions(
        found_suppressions(root, python_files(root)),
        allowed_suppressions((root / "tools" / "allowed_suppressions.toml").read_text("utf-8")),
    )


def _lookup(tool: Toml, path: Sequence[str]) -> object:
    value: object = tool
    for key in path:
        value = value.get(key) if isinstance(value, Mapping) else None
    return value


def _entries(tool: Toml, path: Sequence[str]) -> set[str]:
    value = _lookup(tool, path)
    return {str(entry) for entry in value} if isinstance(value, list) else set()


def _entries_of_table(tool: Toml, path: Sequence[str]) -> Mapping[str, object]:
    table = _lookup(tool, path)
    return table if isinstance(table, Mapping) else {}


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
        if _lookup(tool, path) != wanted
    ]
    for path, allowed in ALLOWED_ENTRIES.items():
        extra = sorted(_entries(tool, path) - allowed)
        if extra:
            problems.append(
                f"pyproject.toml: {_where(path)} lists {', '.join(extra)}; fix the code instead, "
                "or ask to add it to ALLOWED_ENTRIES in tools/checks.py."
            )
    for path, required in REQUIRED_ENTRIES.items():
        if missing := sorted(required - _entries(tool, path)):
            problems.append(f"pyproject.toml: {_where(path)} must list {', '.join(missing)}.")
    return problems


def loosened_settings(config: Toml) -> list[str]:
    """Name every setting that hides code from coverage or silences type or lint errors."""
    tool = config.get("tool", {})
    problems = _pinned_settings(tool)
    problems += [
        f"pyproject.toml: [tool.coverage.{section}] {key} hides code from coverage; "
        "test the code instead."
        for section, keys in HIDING_COVERAGE.items()
        for key in keys
        if key in tool.get("coverage", {}).get(section, {})
    ]
    mypy = tool.get("mypy", {})
    problems += [
        f"pyproject.toml: [tool.mypy] {key} loosens type checking; fix the code instead."
        for key in _loosening_mypy_keys(mypy)
    ]
    problems += [
        f"pyproject.toml: [[tool.mypy.overrides]] for {override.get('module')} sets {key}, "
        "which loosens type checking; fix the code instead."
        for override in mypy.get("overrides", [])
        for key in _loosening_mypy_keys(override)
    ]
    problems += [
        f"pyproject.toml: [tool.{'.'.join(path)}] {key} takes code or rules out of the "
        "linting; fix the code instead."
        for path, keys in EXCLUDING_KEYS.items()
        for key in keys
        if key in _entries_of_table(tool, path)
    ]
    lint = tool.get("ruff", {}).get("lint", {})
    for key in ("per-file-ignores", "extend-per-file-ignores"):
        for glob, codes in lint.get(key, {}).items():
            extra = sorted(set(codes) - ALLOWED_PER_FILE_IGNORES.get(glob, frozenset()))
            if extra:
                problems.append(
                    f'pyproject.toml: [tool.ruff.lint.{key}] "{glob}" ignores {", ".join(extra)}; '
                    "fix the code instead, or ask to add it to ALLOWED_PER_FILE_IGNORES in "
                    "tools/checks.py."
                )
    return problems


def settings(root: Path) -> list[str]:
    return loosened_settings(tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8")))


class _RenameLocals(ast.NodeTransformer):
    """Give every name a function binds the number of its first appearance, parameters first."""

    def __init__(self, parameters: Sequence[str], local: set[str]) -> None:
        self._local = local
        self._numbers: dict[str, str] = {}
        for name in parameters:
            self._number(name)

    def _number(self, name: str) -> str:
        return self._numbers.setdefault(name, f"<local {len(self._numbers)}>")

    def visit_Name(self, node: ast.Name) -> ast.Name:
        if node.id in self._local:
            node.id = self._number(node.id)
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        node.arg = self._number(node.arg)
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.AST:
        if node.name:
            node.name = self._number(node.name)
        return self.generic_visit(node)

    def _rename_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
        node.name = self._number(node.name)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._rename_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._rename_function(node)


def _bound_names(tree: ast.AST) -> set[str]:
    """Names assigned, caught, passed in or defined inside the tree: its local variables."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler | ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.name
        ):
            bound.add(node.name)
    return bound


def _parameters(arguments: ast.arguments) -> list[str]:
    named = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs]
    return [a.arg for a in [*named, arguments.kwarg] if a is not None]


def _body_shape(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Dump the body without its docstring and with local names numbered, so copies match."""
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # the docstring
    module = copy.deepcopy(ast.Module(body=body, type_ignores=[]))
    parameters = _parameters(function.args)
    renamed = _RenameLocals(parameters, _bound_names(module) | set(parameters)).visit(module)
    return ast.dump(renamed, annotate_fields=False)


def twin_functions(sources: Mapping[str, str]) -> list[str]:
    seen: defaultdict[str, list[str]] = defaultdict(list)
    for name, source in sorted(sources.items()):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                statements = sum(isinstance(n, ast.stmt) for n in ast.walk(node)) - 1
                if statements >= TWIN_MIN_STATEMENTS:
                    seen[_body_shape(node)].append(f"{name}:{node.lineno} {node.name}")
    return [
        "Same body written twice; keep one function and call it: " + ", ".join(places)
        for places in seen.values()
        if len(places) > 1
    ]


def twins(root: Path) -> list[str]:
    sources = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in python_files(root)
        if p.suffix == ".py"
    }
    return twin_functions(sources)


def _distribution(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared_dependencies(config: Toml) -> set[str]:
    """Return the normalised names of [project] dependencies, without extras and markers."""
    return {
        _distribution(re.split(r"[\s\[<>=!~;@(]", requirement)[0])
        for requirement in config["project"]["dependencies"]
    }


def _imported_modules(source: str) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def undeclared_imports(sources: Mapping[str, str], declared: set[str]) -> list[str]:
    users: defaultdict[str, list[str]] = defaultdict(list)
    for name, source in sorted(sources.items()):
        for module in _imported_modules(source) - sys.stdlib_module_names - {PACKAGE}:
            distribution = IMPORT_NAMES.get(module, _distribution(module))
            if distribution not in declared:
                users[distribution].append(name)
    return [
        f"{distribution} is imported in {', '.join(files)} but not declared; add "
        f"'{distribution}' to [project] dependencies in pyproject.toml."
        for distribution, files in sorted(users.items())
    ]


def dependencies(root: Path) -> list[str]:
    package = root / "src" / PACKAGE
    sources = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in python_files(package)
        if p.suffix == ".py"
    }
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return undeclared_imports(sources, declared_dependencies(config))


def domain_imports(sources: Mapping[str, str]) -> list[str]:
    """Name every import in the domain layer that is neither standard library nor allowed."""
    return [
        f"{name} imports {module}, which the domain layer may not use; it takes the standard "
        f"library and {', '.join(sorted(DOMAIN_ALLOWED))} only. Move the code that needs it to a "
        "layer above."
        for name, source in sorted(sources.items())
        for module in sorted(
            _imported_modules(source) - sys.stdlib_module_names - {PACKAGE} - DOMAIN_ALLOWED
        )
    ]


def domain(root: Path) -> list[str]:
    folder = root / "src" / PACKAGE / "domain"
    sources = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf-8")
        for p in python_files(folder)
        if p.suffix == ".py"
    }
    return domain_imports(sources)


def wheel_problems(names: Iterable[str]) -> list[str]:
    """Name what is wrong with the files of a built wheel."""
    files = list(names)
    stray = [name for name in files if not name.startswith(WHEEL_PREFIXES)]
    problems = [f"The wheel holds files outside the package: {stray}"] if stray else []
    if WHEEL_REQUIRED not in files:
        problems.append(
            f"The wheel lacks {WHEEL_REQUIRED}, which the 'Typing :: Typed' classifier promises."
        )
    return problems


CHECKS: dict[str, Check] = {
    "suppressions": suppressions,
    "settings": settings,
    "twins": twins,
    "dependencies": dependencies,
    "domain": domain,
}


def run(checks: Mapping[str, Check], names: Sequence[str], root: Path = ROOT) -> int:
    unknown = [n for n in names if n not in checks]
    if unknown or not names:
        sys.stderr.write(f"Name a check: {', '.join(checks)}.\n")
        return 2
    problems = [problem for name in names for problem in checks[name](root)]
    sys.stderr.writelines(f"{problem}\n" for problem in problems)
    return 1 if problems else 0
