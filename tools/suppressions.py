import re
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path

from tools.files import allowed_entries, listed_problems, python_files

SUPPRESSION = re.compile(
    r"#\s*(?P<keyword>(?:ruff:\s*|flake8:\s*)?noqa|type:\s*ignore|pyright:\s*[a-z]+"
    r"|pragma:?\s*no\s*(?:cover|branch)|mypy:\s*[a-z][a-z-]*|fmt:\s*(?:off|skip)|nosec"
    r"|isort:\s*(?:skip_file|skip|off)|complexipy:\s*ignore|codespell:\s*ignore)\b"
    r"(?P<detail>:\s*[A-Z]+[0-9]+(?:\s*,\s*[A-Z]+[0-9]+)*|\[[^\]]*\])?",
    re.IGNORECASE,
)

IN_CODE: Mapping[str, re.Pattern[str]] = {
    "warnings: ignore": re.compile(
        r"""\b(?:(?:filterwarnings|simplefilter)\(\s*(?:action\s*=\s*)?"""
        r"""|catch_warnings\([^()]*\baction\s*=\s*)["']ignore\b"""
    ),
    "test: skip": re.compile(
        r"\b(?:(?:pytest|unittest|mark)\.|from\s+(?:pytest|unittest)\s+import\b.*\b)"
        r"(?:skip(?:if|unless|test)?|xfail|importorskip|expectedfailure)\b",
        re.IGNORECASE,
    ),
}


def _suppression_code(match: re.Match[str]) -> str:
    keyword = " ".join(match["keyword"].lower().split())
    keyword = re.sub(r"^pragma:?\s*no\s*", "pragma: no ", keyword)
    detail = " ".join((match["detail"] or "").split())
    return keyword + (detail.upper() if ":" in detail else detail)


def found_suppressions(root: Path, files: Iterable[Path]) -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for path in files:
        relative, text = path.relative_to(root).as_posix(), path.read_text(encoding="utf-8")
        for line in text.splitlines():
            for match in SUPPRESSION.finditer(line):
                found[(relative, _suppression_code(match))] += 1
        for code, pattern in IN_CODE.items():
            found[(relative, code)] += len(pattern.findall(text))
    return found


def allowed_suppressions(text: str) -> Counter[tuple[str, str]]:
    return allowed_entries(text, "code", "suppression")


def compare_suppressions(
    found: Mapping[tuple[str, str], int], allowed: Mapping[tuple[str, str], int]
) -> list[str]:
    return listed_problems(found, allowed, _unjustified, _stale)


def _unjustified(path: str, code: str, count: int) -> str:
    return (
        f"{path}: '{code}' x{count} is not justified in tools/allowed_suppressions.toml; fix the "
        "cause instead, or ask for the suppression and list it there with its reason."
    )


def _stale(path: str, code: str, found: int, allowed: int) -> str:
    return (
        f"tools/allowed_suppressions.toml: {path} has {found} of '{code}', not {allowed}; "
        "update the entry."
    )


def suppressions(root: Path) -> list[str]:
    return compare_suppressions(
        found_suppressions(root, python_files(root)),
        allowed_suppressions((root / "tools" / "allowed_suppressions.toml").read_text("utf-8")),
    )
