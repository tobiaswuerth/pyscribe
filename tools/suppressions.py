"""Every suppression comment in the code is listed with its reason in allowed_suppressions.toml."""

import re
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from tools.files import python_files

SUPPRESSION = re.compile(
    r"#\s*(?P<keyword>(?:ruff:\s*|flake8:\s*)?noqa|type:\s*ignore|pyright:\s*[a-z]+"
    r"|pragma:?\s*no\s*(?:cover|branch)|mypy:\s*[a-z][a-z-]*|fmt:\s*(?:off|skip)|nosec)\b"
    r"(?P<detail>:\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*|\[[^\]]*\])?",
    re.IGNORECASE,
)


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
