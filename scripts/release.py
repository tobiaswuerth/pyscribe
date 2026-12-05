"""Decide in CI whether this commit on main is a release, and write its release notes.

A version is released once CHANGELOG.md dates its section (`## 2.1.0 - 2026-12-24`, the newest
one, not in the future). Until then the section reads `## 2.1.0 - unreleased` and merges do
nothing. Once dated, two things are planned independently, so a run that failed halfway is
finished by the next one: publish to PyPI while PyPI lacks the version, and create the GitHub
release (and its tag) while that is missing.

Only the standard library runs here: this is the first step of the job that builds what is
published.

    python scripts/release.py plan --notes notes.md   # prints version=, publish=, github_release=

Reads GITHUB_REPOSITORY (owner/name) and, if set, GITHUB_TOKEN.
"""

import argparse
import http.client
import os
import re
import sys
import tomllib
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from http import HTTPStatus
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "pyscribe-app"
TIMEOUT_SECONDS = 30
USER_AGENT = "pyscribe-release"
"""GitHub's API refuses requests without a User-Agent (403)."""
_HEADING = re.compile(r"^## (?P<version>\S+) - (?P<when>\S+)\s*$", re.MULTILINE)

Fetch = Callable[[str, Mapping[str, str]], int]
"""Asks a URL with request headers and returns the HTTP status of the answer."""


class ReleaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class Section:
    released: date | None
    """None while the section is marked unreleased."""
    notes: str
    newest: str
    """The version of the changelog's first section."""


@dataclass(frozen=True)
class Plan:
    version: str
    publish: bool
    github_release: bool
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
            return Section(released=None, notes=notes, newest=headings[0]["version"])
        try:
            return Section(
                released=date.fromisoformat(when), notes=notes, newest=headings[0]["version"]
            )
        except ValueError as error:
            msg = f"CHANGELOG.md: date the {version} section as YYYY-MM-DD or 'unreleased'."
            raise ReleaseError(msg) from error
    msg = f"CHANGELOG.md has no '## {version} - ...' section; add one before merging."
    raise ReleaseError(msg)


def http_status(url: str, headers: Mapping[str, str]) -> int:
    """Return the status of a GET request to the URL's path; redirects are not followed."""
    address = urllib.parse.urlsplit(url)
    connect = (
        http.client.HTTPSConnection if address.scheme == "https" else http.client.HTTPConnection
    )
    connection = connect(address.netloc, timeout=TIMEOUT_SECONDS)
    try:
        connection.request(
            "GET", address.path or "/", headers={"User-Agent": USER_AGENT, **headers}
        )
        return connection.getresponse().status
    except (OSError, http.client.HTTPException) as error:
        msg = f"Could not reach {url}: {error}"
        raise ReleaseError(msg) from error
    finally:
        connection.close()


def _exists(url: str, headers: Mapping[str, str], fetch: Fetch, service: str) -> bool:
    status = fetch(url, headers)
    if status == HTTPStatus.OK:
        return True
    if status == HTTPStatus.NOT_FOUND:
        return False
    msg = f"{service} answered {status} for {url}; run this again later."
    raise ReleaseError(msg)


def on_pypi(version: str, fetch: Fetch = http_status) -> bool:
    url = f"https://pypi.org/pypi/{PACKAGE}/{version}/json"
    return _exists(url, {}, fetch, "PyPI")


def has_github_release(version: str, repository: str, token: str, fetch: Fetch) -> bool:
    url = f"https://api.github.com/repos/{repository}/releases/tags/v{version}"
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return _exists(url, headers, fetch, "GitHub")


def plan(
    pyproject: str,
    changelog: str,
    today: date,
    published: Callable[[str], bool],
    released: Callable[[str], bool],
) -> Plan:
    version = project_version(pyproject)
    section = changelog_section(changelog, version)
    if section.released is None:
        return Plan(
            version,
            publish=False,
            github_release=False,
            reason="marked unreleased",
            notes=section.notes,
        )
    if section.released > today:
        msg = f"CHANGELOG.md: {section.released} is in the future; date {version} today or later."
        raise ReleaseError(msg)
    if section.newest != version:
        msg = (
            f"CHANGELOG.md: {version} is not the newest section ({section.newest} is); "
            "raise the version in pyproject.toml or move its section to the top."
        )
        raise ReleaseError(msg)
    on_index = published(version)
    on_github = released(version)
    steps = [
        "already on PyPI" if on_index else "publish to PyPI",
        "GitHub release exists" if on_github else "create the GitHub release",
    ]
    reason = f"dated {section.released}: {', '.join(steps)}"
    return Plan(version, not on_index, not on_github, reason, section.notes)


def run(
    argv: Sequence[str] | None,
    fetch: Fetch,
    environ: Mapping[str, str],
    today: date,
    root: Path,
) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--notes", type=Path, required=True, help="Where to write the notes.")
    args = parser.parse_args(argv)

    def released(version: str) -> bool:
        if "GITHUB_REPOSITORY" not in environ:
            msg = "Set GITHUB_REPOSITORY (owner/name) to look for the GitHub release."
            raise ReleaseError(msg)
        repository, token = environ["GITHUB_REPOSITORY"], environ.get("GITHUB_TOKEN", "")
        return has_github_release(version, repository, token, fetch)

    result = plan(
        (root / "pyproject.toml").read_text(encoding="utf-8"),
        (root / "CHANGELOG.md").read_text(encoding="utf-8"),
        today,
        lambda version: on_pypi(version, fetch),
        released,
    )
    args.notes.write_text(result.notes + "\n", encoding="utf-8")
    print(f"version={result.version}")
    print(f"publish={str(result.publish).lower()}")
    print(f"github_release={str(result.github_release).lower()}")
    print(f"{result.reason}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> None:
    try:
        run(argv, http_status, os.environ, datetime.now(UTC).date(), ROOT)
    except ReleaseError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
