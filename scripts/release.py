"""Decide in CI whether this commit on main is a release, and write its release notes.

A version is released once CHANGELOG.md dates its section (`## 2.1.0 - 2026-12-24`) and PyPI does
not have it yet. Until then the section reads `## 2.1.0 - unreleased` and merges publish nothing.

    python scripts/release.py plan --notes notes.md   # prints release=..., version=... lines
"""

import argparse
import re
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from http import HTTPStatus
from pathlib import Path

import httpx2

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe-app"
_HEADING = re.compile(r"^## (?P<version>\S+) - (?P<when>\S+)\s*$", re.MULTILINE)


class ReleaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class Section:
    released: date | None
    """None while the section is marked unreleased."""
    notes: str


@dataclass(frozen=True)
class Plan:
    version: str
    release: bool
    reason: str
    notes: str


def project_version(pyproject: str) -> str:
    return str(tomllib.loads(pyproject)["project"]["version"])


def changelog_section(changelog: str, version: str) -> Section:
    headings = list(_HEADING.finditer(changelog))
    for index, heading in enumerate(headings):
        if heading["version"] != version:
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(changelog)
        notes = changelog[heading.end() : end].strip()
        when = heading["when"]
        if when == "unreleased":
            return Section(released=None, notes=notes)
        try:
            return Section(released=date.fromisoformat(when), notes=notes)
        except ValueError as error:
            msg = f"CHANGELOG.md: date the {version} section as YYYY-MM-DD or 'unreleased'."
            raise ReleaseError(msg) from error
    msg = f"CHANGELOG.md has no '## {version} - ...' section; add one before merging."
    raise ReleaseError(msg)


def on_pypi(version: str) -> bool:
    response = httpx2.get(f"https://pypi.org/pypi/{PACKAGE}/{version}/json", timeout=30.0)
    if response.status_code == HTTPStatus.NOT_FOUND:
        return False
    response.raise_for_status()
    return True


def plan(pyproject: str, changelog: str, published: Callable[[str], bool]) -> Plan:
    version = project_version(pyproject)
    section = changelog_section(changelog, version)
    if section.released is None:
        return Plan(version, release=False, reason="marked unreleased", notes=section.notes)
    if published(version):
        return Plan(version, release=False, reason="already on PyPI", notes=section.notes)
    return Plan(version, release=True, reason=f"dated {section.released}", notes=section.notes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--notes", type=Path, required=True, help="Where to write the notes.")
    args = parser.parse_args(argv)
    try:
        result = plan(
            (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
            (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
            on_pypi,
        )
    except ReleaseError as error:
        sys.exit(str(error))
    args.notes.write_text(result.notes + "\n", encoding="utf-8")
    print(f"version={result.version}")
    print(f"release={str(result.release).lower()}")
    print(f"reason={result.reason}", file=sys.stderr)


if __name__ == "__main__":
    main()
