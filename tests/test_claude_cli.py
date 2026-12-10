import json
import os
import sys
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import override

import pytest
from fakes import FakeJobs, times_out_once_running
from hang_guards import WAIT_S, guarded, process_ends, wait_until

from pyscribe.summary.claude_cli import API_KEY_IGNORED, INSTALL_HELP, ClaudeCli
from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import Runner

FAKE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"


def test_returns_the_title_and_markdown_claude_wrote() -> None:
    assert ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "haiku", language="German"
    ) == Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


class _Seen(Mapping[str, object]):
    def __init__(self, path: Path) -> None:
        self._path = path

    def _read(self) -> dict[str, object]:
        seen: dict[str, object] = json.loads(self._path.read_text(encoding="utf-8"))
        return seen

    @override
    def __getitem__(self, key: str) -> object:
        return self._read()[key]

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(self._read())

    @override
    def __len__(self) -> int:
        return len(self._read())


def _seen_by_claude(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> _Seen:
    path = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLAUDE_SEEN", str(path))
    return _Seen(path)


def test_runs_as_isolated_text_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = _seen_by_claude(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")  # would bill an API account instead
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("project instructions", encoding="utf-8")

    ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "sonnet", language="German"
    )

    argv = seen["argv"]
    assert isinstance(argv, list)
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""
    assert {"--strict-mcp-config", "--no-session-persistence", "--json-schema"} <= set(argv)
    assert json.loads(argv[argv.index("--json-schema") + 1]) == {
        "type": "object",
        "properties": {"title": {"type": "string"}, "summary_markdown": {"type": "string"}},
        "required": ["title", "summary_markdown"],
        "additionalProperties": False,
    }
    assert seen["cwd_entries"] == []  # an empty folder: no CLAUDE.md or settings apply
    assert seen["api_key_set"] is False
    assert TRANSCRIPT in str(seen["stdin"])


def test_the_notes_are_asked_for_in_the_language_of_the_meeting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen_by_claude(monkeypatch, tmp_path)

    ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "haiku", language="German"
    )

    argv = seen["argv"]
    assert isinstance(argv, list)
    asked = str(seen["stdin"]).split("<transcript>")[0]
    assert "in German" in asked
    assert "headings" in asked
    assert "German" not in " ".join(argv)


def test_notes_for_a_transcript_of_unknown_language_are_asked_for_in_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen_by_claude(monkeypatch, tmp_path)

    ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(TRANSCRIPT, "haiku", language=" ")

    asked = str(seen["stdin"]).split("<transcript>")[0]
    assert "in the language spoken in it" in asked
    assert "  " not in asked


@pytest.mark.parametrize("key_set", [True, False])
def test_a_missing_login_says_that_an_api_key_in_the_environment_is_not_used(
    monkeypatch: pytest.MonkeyPatch, *, key_set: bool
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "not_logged_in")
    if key_set:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")
    else:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(SummaryError) as raised:
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )

    not_used = f" {API_KEY_IGNORED}" if key_set else ""
    assert str(raised.value) == (
        f"Claude could not summarize: Not logged in · Please run /login{not_used} {INSTALL_HELP}"
    )
    assert "run `claude` once to log in" in str(raised.value)


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("not_logged_in", r"Not logged in.*Install Claude Code"),
        ("overloaded", r"could not summarize: Overloaded, retry later$"),
        ("empty", "empty summary"),
        ("crash", r"exit code 3.*fatal error"),
    ],
)
def test_failures_say_what_happened(mode: str, error: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)

    with pytest.raises(SummaryError, match=error):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "haiku", language="German"
        )


def test_a_missing_claude_command_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.chdir(tmp_path)  # Windows looks in the current folder too

    with pytest.raises(SummaryError, match=r"not found.*Install Claude Code"):
        ClaudeCli(runner=Runner(timeout_s=WAIT_S)).summarize(TRANSCRIPT, "haiku", language="German")


def test_the_claude_found_on_the_path_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    shim = Path(_shim(folder)[0])
    shim.rename(folder / ("claude.cmd" if os.name == "nt" else "claude"))
    monkeypatch.setenv("PATH", str(folder))

    notes = ClaudeCli(runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "haiku", language="German"
    )

    assert notes == Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


def _shim(folder: Path) -> list[str]:
    # An npm install gives a script that starts the program, via a shell.
    python, fake = sys.executable, FAKE[1]
    if os.name == "nt":
        shim = folder / "claude.cmd"
        shim.write_text(f'@"{python}" "{fake}" %*\r\n', encoding="utf-8")
    else:
        shim = folder / "claude.sh"
        shim.write_text(f'#!/bin/sh\n"{python}" "{fake}" "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    return [str(shim)]


@pytest.mark.parametrize("through_shim", [False, True], ids=["program", "shell-script"])
def test_a_claude_that_takes_too_long_is_stopped_with_everything_it_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, through_shim: bool
) -> None:
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    command = _shim(tmp_path) if through_shim else FAKE
    cli = ClaudeCli(command, runner=Runner(timeout_s=60, wait=times_out_once_running(started)))

    with pytest.raises(SummaryError, match=r"^Claude did not answer within 1 min; try again\.$"):
        guarded(lambda: cli.summarize(TRANSCRIPT, "haiku", language="German"), raising=SummaryError)

    assert process_ends(int(started.read_text(encoding="utf-8")))


def _summarize_in_background(cli: ClaudeCli) -> tuple[threading.Thread, list[SummaryError]]:
    errors: list[SummaryError] = []

    def run() -> None:
        try:
            cli.summarize(TRANSCRIPT, "haiku", language="German")
        except SummaryError as error:
            errors.append(error)

    worker = threading.Thread(target=run)
    worker.start()
    return worker, errors


@pytest.mark.parametrize("through_shim", [False, True], ids=["program", "shell-script"])
def test_closing_the_app_ends_a_running_claude_with_everything_it_started(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, through_shim: bool
) -> None:
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    runner = Runner(timeout_s=2 * WAIT_S)
    cli = ClaudeCli(_shim(tmp_path) if through_shim else FAKE, runner=runner)
    worker, errors = _summarize_in_background(cli)
    wait_until(started.exists)

    runner.shutdown()
    worker.join(timeout=WAIT_S)

    assert not worker.is_alive()
    assert process_ends(int(started.read_text(encoding="utf-8")))
    [error] = errors
    assert "PyScribe is closing" in str(error)
    assert "Summarize again" in str(error)


def test_no_claude_is_started_once_the_app_is_closing() -> None:
    runner = Runner(timeout_s=WAIT_S)
    cli = ClaudeCli(FAKE, runner=runner)
    runner.shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        cli.summarize(TRANSCRIPT, "haiku", language="German")


def test_closing_the_app_with_nothing_running_is_harmless() -> None:
    runner = Runner(timeout_s=WAIT_S)

    runner.shutdown()
    runner.shutdown()


def test_the_wait_is_reported_in_minutes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    runner = Runner(timeout_s=90, wait=times_out_once_running(started))

    with pytest.raises(SummaryError, match=r"^Claude did not answer within 1\.5 min; try again\.$"):
        ClaudeCli(FAKE, runner=runner).summarize(TRANSCRIPT, "haiku", language="German")


def test_closing_the_app_leaves_a_claude_that_already_finished_alone() -> None:
    jobs = FakeJobs()
    runner = Runner(timeout_s=WAIT_S, jobs=jobs)
    ClaudeCli(FAKE, runner=runner).summarize(TRANSCRIPT, "haiku", language="German")
    assert jobs.ended == jobs.started

    runner.shutdown()

    assert jobs.ended == jobs.started


@pytest.mark.parametrize("language", ['de"&echo PWNED&"', "German %PATH%", "en\n-p hello"])
def test_nothing_from_the_recording_reaches_the_command_line(
    language: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A transcript's language comes from its file; a `.cmd` shim hands the line to cmd.exe."""
    seen = _seen_by_claude(monkeypatch, tmp_path)

    ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "haiku", language=language
    )

    argv = seen["argv"]
    assert isinstance(argv, list)
    assert not any(part in " ".join(argv) for part in ("PWNED", "%PATH%", "Grüezi", "hello"))
    assert language.strip() in str(seen["stdin"])


@pytest.mark.parametrize("model", ["x&y", "--dangerously-skip-permissions", "a b", ""])
def test_a_model_that_is_no_plain_name_is_refused(model: str) -> None:
    with pytest.raises(SummaryError, match="model name"):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, model, language="German"
        )


def test_the_command_line_is_exactly_what_keeps_claude_from_acting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen_by_claude(monkeypatch, tmp_path)

    ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        TRANSCRIPT, "sonnet", language="German"
    )

    argv = seen["argv"]
    assert isinstance(argv, list)
    schema, system = argv[argv.index("--json-schema") + 1], argv[argv.index("--system-prompt") + 1]
    assert argv == [
        "-p",
        "--model",
        "sonnet",
        "--output-format",
        "json",
        "--json-schema",
        schema,
        "--system-prompt",
        system,
        "--tools",
        "",
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--max-budget-usd",
        "2.0",
    ]


def test_a_transcript_with_a_broken_character_is_still_summarized() -> None:
    broken = TRANSCRIPT + "[00:00:09] Speaker 2: \ud800\n"

    notes = ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
        broken, "haiku", language="German"
    )

    assert notes.title == "Plan für Q1"


def test_claude_without_a_model_says_to_choose_one() -> None:
    with pytest.raises(
        SummaryError, match=r"^Claude needs a model name: choose one in the settings\.$"
    ):
        ClaudeCli(FAKE, runner=Runner(timeout_s=WAIT_S)).summarize(
            TRANSCRIPT, "", language="German"
        )
