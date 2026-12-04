"""Repository checks: every suppression is justified, and no function body is written twice."""

import ast
import re
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIPPED = {"__pycache__", "recordings", "build", "dist"}
"""Folders never checked, besides hidden ones (.venv, .git, .nox, caches)."""
SUPPRESSION = re.compile(
    r"#\s*(?P<code>noqa(?::\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*)?"
    r"|type:\s*ignore(?:\[[^\]]*\])?|pragma:\s*no\s*cover)"
)
TWIN_MIN_STATEMENTS = 3
"""Shorter bodies (a return, a delegation) may repeat; longer ones belong in one function."""

Check = Callable[[Path], list[str]]


def python_files(root: Path) -> list[Path]:
    found: list[Path] = []
    for folder, subfolders, files in root.walk():
        subfolders[:] = sorted(d for d in subfolders if not d.startswith(".") and d not in SKIPPED)
        found += [folder / f for f in sorted(files) if f.endswith((".py", ".pyi"))]
    return found


def found_suppressions(root: Path, files: Iterable[Path]) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            for match in SUPPRESSION.finditer(line):
                code = " ".join(match["code"].split()).rstrip(" -")
                found[(path.relative_to(root).as_posix(), code)] += 1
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


def _body_shape(function: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # the docstring
    return ast.dump(ast.Module(body=body, type_ignores=[]), annotate_fields=False)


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


CHECKS: dict[str, Check] = {"suppressions": suppressions, "twins": twins}


def run(checks: Mapping[str, Check], names: Sequence[str], root: Path = ROOT) -> int:
    unknown = [n for n in names if n not in checks]
    if unknown or not names:
        sys.stderr.write(f"Name a check: {', '.join(checks)}.\n")
        return 2
    problems = [problem for name in names for problem in checks[name](root)]
    sys.stderr.writelines(f"{problem}\n" for problem in problems)
    return 1 if problems else 0
