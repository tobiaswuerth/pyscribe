import http.client
import re
import runpy
import socket
import sys
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from hang_guards import joined
from release import (
    ROOT,
    TIMEOUT_SECONDS,
    ReleaseError,
    changelog_section,
    has_github_release,
    http_status,
    main,
    on_pypi,
    plan,
    run,
)

PYPROJECT = '[project]\nname = "pyscribe-app"\nversion = "2.1.0"\n'
TODAY = date(2026, 12, 24)
REPOSITORY = "example-owner/example-repo"
Fetch = Callable[[str, Mapping[str, str]], int]


def _changelog(heading: str) -> str:
    return f"# Changelog\n\n{heading}\n\n- New thing.\n\n## 2.0.0 - 2026-12-01\n\n- Old thing.\n"


def _no(version: str) -> bool:
    del version
    return False


def _yes(version: str) -> bool:
    del version
    return True


def test_a_dated_section_that_is_nowhere_yet_is_published_and_released_with_its_notes() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), TODAY, _no, _no)

    assert (result.publish, result.github_release) == (True, True)
    assert result.version == "2.1.0"
    assert result.notes == "- New thing."
    assert result.reason == "dated 2026-12-24: publish to PyPI, create the GitHub release"


def test_an_unreleased_section_does_nothing() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - unreleased"), TODAY, _no, _no)

    assert (result.publish, result.github_release) == (False, False)
    assert result.reason == "marked unreleased"


def test_a_version_on_pypi_without_a_github_release_still_gets_the_release() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), TODAY, _yes, _no)

    assert (result.publish, result.github_release) == (False, True)
    assert result.reason == "dated 2026-12-24: already on PyPI, create the GitHub release"


def test_a_release_without_a_pypi_upload_still_gets_published() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), TODAY, _no, _yes)

    assert (result.publish, result.github_release) == (True, False)
    assert result.reason == "dated 2026-12-24: publish to PyPI, GitHub release exists"


def test_a_version_that_is_everywhere_is_left_alone() -> None:
    result = plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), TODAY, _yes, _yes)

    assert (result.publish, result.github_release) == (False, False)
    assert result.reason == "dated 2026-12-24: already on PyPI, GitHub release exists"


def test_the_services_are_asked_only_for_a_dated_section() -> None:
    def fail(version: str) -> bool:
        raise AssertionError(version)

    plan(PYPROJECT, _changelog("## 2.1.0 - unreleased"), TODAY, fail, fail)


def test_today_is_a_valid_date_but_tomorrow_is_not() -> None:
    plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-24"), TODAY, _no, _no)

    with pytest.raises(ReleaseError) as error:
        plan(PYPROJECT, _changelog("## 2.1.0 - 2026-12-25"), TODAY, _no, _no)
    assert str(error.value) == (
        "CHANGELOG.md: 2026-12-25 is in the future; date 2.1.0 today or later."
    )


def test_the_released_section_must_be_the_newest_one() -> None:
    changelog = _changelog("## 2.2.0 - unreleased").replace("## 2.0.0", "## 2.1.0")

    with pytest.raises(ReleaseError) as error:
        plan(PYPROJECT, changelog, TODAY, _no, _no)
    assert str(error.value) == (
        "CHANGELOG.md: 2.1.0 is not the newest section (2.2.0 is); "
        "raise the version in pyproject.toml or move its section to the top."
    )


def test_the_last_section_runs_to_the_end_of_the_file() -> None:
    section = changelog_section(_changelog("## 2.1.0 - unreleased"), "2.0.0")

    assert section.released == date(2026, 12, 1)
    assert section.notes == "- Old thing."
    assert section.newest == "2.1.0"


@pytest.mark.parametrize(
    ("heading", "error"),
    [
        ("## 2.0.9 - 2026-12-24", "no '## 2.1.0 - ...' section"),
        ("## 2.1.0 - soon", "YYYY-MM-DD or 'unreleased'"),
    ],
)
def test_a_missing_or_undated_section_says_how_to_fix_it(heading: str, error: str) -> None:
    with pytest.raises(ReleaseError, match=error):
        plan(PYPROJECT, _changelog(heading), TODAY, _no, _no)


def test_the_repository_changelog_has_a_section_for_the_current_version() -> None:
    result = plan(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
        date.max,
        _no,
        _no,
    )
    assert result.notes


def _answers(status: int) -> Fetch:
    def fetch(url: str, headers: Mapping[str, str]) -> int:
        del url, headers
        return status

    return fetch


def test_pypi_has_a_version_when_it_answers_200_and_lacks_it_on_404() -> None:
    assert on_pypi("2.1.0", _answers(200))
    assert not on_pypi("2.1.0", _answers(404))


@pytest.mark.parametrize("status", [301, 403, 429, 500, 503])
def test_any_other_answer_from_pypi_is_an_error_not_a_guess(status: int) -> None:
    with pytest.raises(ReleaseError, match=rf"PyPI answered {status}"):
        on_pypi("2.1.0", _answers(status))


def test_pypi_is_asked_about_the_version_of_this_package() -> None:
    asked: list[str] = []

    def fetch(url: str, headers: Mapping[str, str]) -> int:
        del headers
        asked.append(url)
        return 200

    on_pypi("2.1.0", fetch)

    assert asked == ["https://pypi.org/pypi/pyscribe-app/2.1.0/json"]


def test_a_github_release_exists_on_200_and_is_missing_on_404() -> None:
    assert has_github_release("2.1.0", REPOSITORY, "", _answers(200))
    assert not has_github_release("2.1.0", REPOSITORY, "", _answers(404))
    with pytest.raises(ReleaseError, match="GitHub answered 502"):
        has_github_release("2.1.0", REPOSITORY, "", _answers(502))


def test_github_is_asked_for_the_tag_with_the_token_when_there_is_one() -> None:
    asked: list[tuple[str, Mapping[str, str]]] = []

    def fetch(url: str, headers: Mapping[str, str]) -> int:
        asked.append((url, headers))
        return 200

    has_github_release("2.1.0", REPOSITORY, "secret", fetch)
    has_github_release("2.1.0", REPOSITORY, "", fetch)

    url = f"https://api.github.com/repos/{REPOSITORY}/releases/tags/v2.1.0"
    assert [u for u, _ in asked] == [url, url]
    assert asked[0][1]["Authorization"] == "Bearer secret"
    assert "Authorization" not in asked[1][1]
    assert all(h["Accept"] == "application/vnd.github+json" for _, h in asked)


class _Server:
    def __init__(self) -> None:
        self.requests: list[str] = []
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"

    def serve(self, statuses: Sequence[int | None]) -> None:
        for status in statuses:
            connection, _ = self.listener.accept()
            with connection, connection.makefile("rb") as sent:
                self.requests.append(b"".join(iter(sent.readline, b"\r\n")).decode("latin-1"))
                if status is None:
                    continue
                reply = f"HTTP/1.1 {status} Reply\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                connection.sendall(reply.encode("ascii"))


@contextmanager
def _serving(statuses: Sequence[int | None]) -> Iterator[_Server]:
    server = _Server()
    # A daemon, so a test that fails before its last request leaves no process waiting on exit.
    thread = threading.Thread(target=server.serve, args=(statuses,), daemon=True)
    thread.start()
    try:
        yield server
        joined(thread, what="the test server")
    finally:
        server.listener.close()


def test_http_status_reports_the_status_of_real_answers_whatever_it_is() -> None:
    with _serving([200, 404, 503]) as server:
        statuses = [http_status(server.url, {}) for _ in range(3)]

    assert statuses == [200, 404, 503]


def test_http_status_asks_for_the_path_of_the_url_or_the_root() -> None:
    with _serving([200, 200]) as server:
        http_status(f"{server.url}/some/path", {})
        http_status(server.url, {})

    assert [r.split(" HTTP", 1)[0] for r in server.requests] == ["GET /some/path", "GET /"]


def test_http_status_never_waits_forever(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    class Connection:
        def __init__(self, host: str, timeout: float) -> None:
            del host
            timeouts.append(timeout)

        def request(self, method: str, path: str, headers: Mapping[str, str]) -> None:
            pass

        def getresponse(self) -> SimpleNamespace:
            return SimpleNamespace(status=200)

        def close(self) -> None:
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Connection)

    assert http_status("https://example.org/x", {}) == 200
    assert timeouts == [TIMEOUT_SECONDS]
    assert 0 < TIMEOUT_SECONDS <= 60


def test_http_status_sends_the_headers() -> None:
    with _serving([204]) as server:
        http_status(server.url, {"X-Probe": "yes"})

    assert "x-probe: yes" in server.requests[0].lower()


def test_http_status_names_itself_as_github_requires() -> None:
    """GitHub's API answers 403 to a request without a User-Agent."""
    with _serving([204, 204]) as server:
        http_status(server.url, {})
        http_status(server.url, {"User-Agent": "custom"})

    assert "user-agent: pyscribe-release" in server.requests[0].lower()
    assert "user-agent: custom" in server.requests[1].lower()


def test_http_status_names_the_address_that_gave_no_answer() -> None:
    with (
        _serving([None]) as server,
        pytest.raises(ReleaseError, match=f"Could not reach {re.escape(server.url)}/: "),
    ):
        http_status(f"{server.url}/", {})


def _repository(root: Path, heading: str) -> None:
    (root / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    (root / "CHANGELOG.md").write_text(_changelog(heading), encoding="utf-8")


def _by_service(pypi: int, github: int) -> Fetch:
    def fetch(url: str, headers: Mapping[str, str]) -> int:
        del headers
        return pypi if "pypi.org" in url else github

    return fetch


def test_run_writes_the_notes_and_prints_what_the_workflow_needs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _repository(tmp_path, "## 2.1.0 - 2026-12-24")
    notes = tmp_path / "notes.md"

    run(
        ["plan", "--notes", str(notes)],
        _by_service(pypi=200, github=404),
        {"GITHUB_REPOSITORY": REPOSITORY},
        TODAY,
        tmp_path,
    )

    output = capsys.readouterr()
    assert output.out == "version=2.1.0\npublish=false\ngithub_release=true\n"
    assert output.err == "dated 2026-12-24: already on PyPI, create the GitHub release\n"
    assert notes.read_text(encoding="utf-8") == "- New thing.\n"


def test_run_needs_to_know_the_repository_for_a_dated_section(tmp_path: Path) -> None:
    _repository(tmp_path, "## 2.1.0 - 2026-12-24")

    with pytest.raises(ReleaseError, match="GITHUB_REPOSITORY"):
        run(["plan", "--notes", str(tmp_path / "n.md")], _answers(200), {}, TODAY, tmp_path)


def test_main_takes_the_repository_and_its_token_from_the_environment_for_github_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GITHUB_REPOSITORY", REPOSITORY)
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    _repository(tmp_path, "## 2.1.0 - 2000-01-01")

    sent: dict[str, dict[str, str]] = {}

    def fetch(url: str, headers: Mapping[str, str]) -> int:
        sent[url] = dict(headers)
        return 404

    main(["plan", "--notes", str(tmp_path / "n.md")], fetch=fetch, root=tmp_path)

    assert capsys.readouterr().out == "version=2.1.0\npublish=true\ngithub_release=true\n"
    tokens = {url: headers.get("Authorization") for url, headers in sent.items()}
    assert tokens == {
        "https://pypi.org/pypi/pyscribe-app/2.1.0/json": None,
        f"https://api.github.com/repos/{REPOSITORY}/releases/tags/v2.1.0": "Bearer secret",
    }


def test_main_stops_with_the_message_when_the_changelog_is_wrong(tmp_path: Path) -> None:
    _repository(tmp_path, "## 2.1.0 - 2999-01-01")

    with pytest.raises(SystemExit, match="in the future"):
        main(["plan", "--notes", str(tmp_path / "n.md")], root=tmp_path)
    assert not (tmp_path / "n.md").exists()


def test_main_needs_the_notes_file_argument() -> None:
    with pytest.raises(SystemExit) as exited:
        main(["plan"])

    assert exited.value.code == 2


def test_the_help_keeps_the_lines_of_the_description(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--help"])

    assert exited.value.code == 0
    assert "\n    python scripts/release.py plan --notes notes.md" in capsys.readouterr().out


def test_run_as_a_script_it_parses_the_command_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["release.py"])

    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(ROOT / "scripts" / "release.py"), run_name="__main__")

    assert exited.value.code == 2
