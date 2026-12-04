from datetime import date

import pytest
from release import ROOT, ReleaseError, changelog_section, plan

PYPROJECT = '[project]\nname = "pyscribe-app"\nversion = "2.1.0"\n'


def _changelog(heading: str) -> str:
    return f"# Changelog\n\n{heading}\n\n- New thing.\n\n## 2.0.0 - 2026-12-01\n\n- Old thing.\n"


def _never_published(version: str) -> bool:
    del version
    return False


def test_a_dated_section_not_on_pypi_is_released_with_its_notes() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), _never_published)

    assert result.release
    assert result.version == "2.1.0"
    assert result.notes == "- New thing."


def test_an_unreleased_section_publishes_nothing() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - unreleased"), _never_published)

    assert not result.release
    assert result.reason == "marked unreleased"


def test_a_version_already_on_pypi_is_not_published_again() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), lambda _: True)

    assert not result.release
    assert result.reason == "already on PyPI"


def test_the_last_section_runs_to_the_end_of_the_file() -> None:
    section = changelog_section(_changelog("## 2.1.0 - unreleased"), "2.0.0")

    assert section == section.__class__(released=date(2026, 12, 1), notes="- Old thing.")


@pytest.mark.parametrize(
    ("heading", "error"),
    [
        ("## 2.0.9 - 2026-12-24", "no '## 2.1.0 - ...' section"),
        ("## 2.1.0 - soon", "YYYY-MM-DD or 'unreleased'"),
    ],
)
def test_a_missing_or_undated_section_says_how_to_fix_it(heading: str, error: str) -> None:
    with pytest.raises(ReleaseError, match=error):
        plan(PYPROJECT, _changelog(heading), _never_published)


def test_the_repository_changelog_has_a_section_for_the_current_version() -> None:
    result = plan(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
        _never_published,
    )
    assert result.notes
