import re
from collections import Counter
from pathlib import Path

import coverage.config
import pytest
from sample_repo import MARK, SUPPRESSED, write_repo

from tools.files import python_files
from tools.suppressions import (
    allowed_suppressions,
    compare_suppressions,
    found_suppressions,
    suppressions,
)


def _unjustified(path: str, code: str, count: int) -> str:
    return (
        f"{path}: '{code}' x{count} is not justified in tools/allowed_suppressions.toml; fix the "
        "cause instead, or ask for the suppression and list it there with its reason."
    )


def test_every_kind_of_suppression_is_found_with_its_code(tmp_path: Path) -> None:
    root = write_repo(tmp_path, {"src/m.py": SUPPRESSED})

    assert found_suppressions(root, python_files(root)) == Counter(
        {
            ("src/m.py", "noqa: SLF001"): 1,
            ("src/m.py", "type: ignore[arg-type]"): 1,
            ("src/m.py", "noqa:E501, PLR2004"): 1,
            ("src/m.py", "pragma: no cover"): 1,
            ("src/m.py", "noqa"): 1,
        }
    )


def test_warnings_silenced_in_code_are_suppressions_too(tmp_path: Path) -> None:
    ignore = "ignore"  # spelled apart, so this file silences nothing itself
    code = (
        "import warnings\n"
        f'warnings.filterwarnings("{ignore}", message="m", category=UserWarning)\n'
        f"warnings.simplefilter('{ignore}')\n"
        f"warnings.filterwarnings(action='{ignore}')\n"
        'warnings.simplefilter("always")\n'
        f'warnings.filterwarnings(\n    "{ignore}", message="m", category=UserWarning\n)\n'
        f'with warnings.catch_warnings(action="{ignore}"):\n    pass\n'
        f'with warnings.catch_warnings(record=True, action="{ignore}"):\n    pass\n'
        "with warnings.catch_warnings(record=True):\n    pass\n"
        "from warnings import catch_warnings, filterwarnings\n"
        f'filterwarnings("{ignore}")\n'
        f'with catch_warnings(action="{ignore}"):\n    pass\n'
        f'@pytest.mark.filterwarnings("{ignore}::DeprecationWarning")\n'
        '@pytest.mark.filterwarnings("error::DeprecationWarning")\n'
        "def test_a(): pass\n"
    )
    root = write_repo(tmp_path, {"src/m.py": code})

    assert found_suppressions(root, python_files(root)) == Counter(
        {("src/m.py", "warnings: ignore"): 9}
    )


@pytest.mark.parametrize(
    "way",
    [
        "@pytest.mark.{}",
        '@pytest.mark.{}(reason="slow")',
        '@mark.{}(sys.platform == "win32", reason="slow")',
        "pytestmark = pytest.mark.{}",
        'pytest.{}("not today")',
        '@unittest.{}("not today")',
        "from pytest import {}",
    ],
)
@pytest.mark.parametrize(
    "word",
    [
        "skip",
        "skipif",
        "skipIf",
        "skipUnless",
        "SkipTest",
        "xfail",
        "importorskip",
        "expectedFailure",
    ],
)
def test_a_test_that_is_skipped_or_may_fail_is_a_suppression(
    tmp_path: Path, way: str, word: str
) -> None:
    root = write_repo(tmp_path, {"tests/test_m.py": f"{way.format(word)}\n"})

    assert found_suppressions(root, python_files(root)) == Counter(
        {("tests/test_m.py", "test: skip"): 1}
    )


@pytest.mark.parametrize(
    "line",
    [
        "mark.skipped = True",
        "timeline.skip(3)",
        'pytest.fail("skip")',
        "from m import skip_silence",
    ],
)
def test_code_that_only_speaks_of_skipping_is_no_suppression(tmp_path: Path, line: str) -> None:
    root = write_repo(tmp_path, {"m.py": f"{line}\n"})

    assert found_suppressions(root, python_files(root)) == Counter()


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
        ("isort: skip", "isort: skip"),
        ("isort: skip_file", "isort: skip_file"),
        ("isort: off", "isort: off"),
        ("complexipy: ignore", "complexipy: ignore"),
        ("codespell:ignore", "codespell:ignore"),
    ],
)
def test_every_way_to_switch_a_check_off_is_found_in_any_case(
    tmp_path: Path, comment: str, code: str
) -> None:
    root = write_repo(tmp_path, {"m.py": f"x = 1  {MARK} {comment}\n"})

    assert found_suppressions(root, python_files(root)) == Counter({("m.py", code): 1})


def test_every_comment_coverage_excludes_by_default_is_found(tmp_path: Path) -> None:
    patterns = [*coverage.config.DEFAULT_EXCLUDE[:1], *coverage.config.DEFAULT_PARTIAL]
    spellings = ["pragma: no cover", "pragma no cover", "PRAGMA:NO COVER", "pragma:no branch"]
    for spelling in spellings:
        assert any(re.search(pattern, f"{MARK} {spelling}") for pattern in patterns)
        root = write_repo(tmp_path, {"m.py": f"x = 1  {MARK} {spelling}\n"})
        assert found_suppressions(root, python_files(root)), spelling


@pytest.mark.parametrize(
    "comment", ["no cover needed", "fmt: offset", "type: ignored", "nosecurity", "ruff: format"]
)
def test_words_that_only_start_like_a_suppression_are_not_one(tmp_path: Path, comment: str) -> None:
    root = write_repo(tmp_path, {"m.py": f"x = 1  {MARK} {comment}\n"})

    assert found_suppressions(root, python_files(root)) == Counter()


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
    root = write_repo(
        tmp_path,
        {"src/m.py": f"a = 1  {MARK} noqa: SLF001\n", "tools/allowed_suppressions.toml": allowlist},
    )
    assert suppressions(root) == []

    dirty = f"a = 1  {MARK} noqa: SLF001\nb = 2  {MARK} type: ignore\n"
    (root / "src" / "m.py").write_text(dirty, "utf-8")
    assert [p.split(":", 1)[0] for p in suppressions(root)] == ["src/m.py"]
