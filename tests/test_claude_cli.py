import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fakes import WAIT_S, wait_until

from pyscribe.summary import claude_cli
from pyscribe.summary.claude_cli import ClaudeCli, Notes, SummaryError

FAKE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"


def test_returns_the_title_and_markdown_claude_wrote() -> None:
    assert ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(
        TRANSCRIPT, "haiku", language="German"
    ) == Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


def _seen_by_claude(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Fill the returned dict with what the fake Claude saw, once a summary ran."""
    seen: dict[str, object] = {}
    real_notes = claude_cli._notes

    def capture(done: subprocess.CompletedProcess[bytes], *, api_key_ignored: bool) -> Notes:
        seen.update(json.loads(json.loads(done.stdout)["result"]))
        return real_notes(done, api_key_ignored=api_key_ignored)

    monkeypatch.setattr(claude_cli, "_notes", capture)
    return seen


def test_runs_as_isolated_text_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen = _seen_by_claude(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")  # would bill an API account instead
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("project instructions", encoding="utf-8")

    ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "sonnet", language="German")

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
    assert seen["first_line"] == TRANSCRIPT.strip()  # the transcript went in as UTF-8 on stdin


def test_the_notes_are_asked_for_in_the_language_of_the_meeting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _seen_by_claude(monkeypatch)

    ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")

    argv = seen["argv"]
    assert isinstance(argv, list)
    asked = argv[argv.index("-p") + 1]
    assert "in German" in asked  # named, not left to be guessed from English instructions
    assert "headings" in asked  # the section headings too, not only the text
    assert "German" not in argv[argv.index("--system-prompt") + 1]  # one prompt for all


def test_notes_for_a_transcript_of_unknown_language_are_asked_for_in_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _seen_by_claude(monkeypatch)

    ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language=" ")

    argv = seen["argv"]
    assert isinstance(argv, list)
    asked = argv[argv.index("-p") + 1]
    assert "in the language spoken in it" in asked
    assert "  " not in asked  # no blank where a language name would be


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
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")

    assert ("ANTHROPIC_API_KEY in the environment is not used" in str(raised.value)) is key_set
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
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")


def test_a_missing_claude_command_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(SummaryError, match=r"not found.*Install Claude Code"):
        ClaudeCli(timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")


class _Spawned:
    """A started program that answers at once."""

    returncode = 0

    def communicate(self, data: bytes = b"", timeout: float = 0) -> tuple[bytes, bytes]:
        del data, timeout
        reply = {"structured_output": {"title": "T", "summary_markdown": "M"}}
        return json.dumps(reply).encode(), b""


def test_the_command_found_on_the_path_runs_with_the_summary_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[list[str]] = []

    def spawn(argv: list[str], **_options: object) -> _Spawned:
        ran.append(argv)
        return _Spawned()

    monkeypatch.setattr(shutil, "which", lambda _name: "/opt/example/claude")
    monkeypatch.setattr(claude_cli, "_spawn", spawn)

    assert ClaudeCli(timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German") == Notes(
        "T", "M"
    )
    assert ran[0][:2] == ["/opt/example/claude", "-p"]


def _shim(folder: Path) -> list[str]:
    """Write what an npm install gives: a script that starts the program, via a shell."""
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
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")  # the fake sleeps 8 s
    command = _shim(tmp_path) if through_shim else FAKE
    started = time.monotonic()

    with pytest.raises(SummaryError, match=r"did not answer within [\d.]+ min; try again\."):
        ClaudeCli(command, timeout_s=1.0).summarize(TRANSCRIPT, "haiku", language="German")

    assert time.monotonic() - started < 5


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
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")  # the fake sleeps 8 s
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    cli = ClaudeCli(_shim(tmp_path) if through_shim else FAKE, timeout_s=WAIT_S)
    worker, errors = _summarize_in_background(cli)
    wait_until(started.exists)
    closed = time.monotonic()

    cli.shutdown()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert time.monotonic() - closed < 5
    [error] = errors
    assert "PyScribe is closing" in str(error)
    assert "Summarize again" in str(error)


def test_no_claude_is_started_once_the_app_is_closing() -> None:
    cli = ClaudeCli(FAKE, timeout_s=WAIT_S)
    cli.shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        cli.summarize(TRANSCRIPT, "haiku", language="German")


def test_closing_the_app_with_nothing_running_is_harmless() -> None:
    cli = ClaudeCli(FAKE, timeout_s=WAIT_S)

    cli.shutdown()
    cli.shutdown()


def test_the_wait_is_reported_in_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def spawn(argv: list[str], **_options: object) -> subprocess.Popen[bytes]:
        raise subprocess.TimeoutExpired(argv, 180.0)

    monkeypatch.setattr(claude_cli, "_spawn", spawn)

    with pytest.raises(SummaryError, match=r"did not answer within 3 min; try again\."):
        ClaudeCli(FAKE, timeout_s=180.0).summarize(TRANSCRIPT, "haiku", language="German")


def test_posix_ends_the_whole_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: killed.append((pid, sig)))

    claude_cli._kill_posix(4242)

    assert killed == [(-4242, 9)]


def test_posix_ignores_a_group_that_is_already_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(_pid: int, _sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", gone)

    claude_cli._kill_posix(4242)


def test_windows_ends_the_whole_process_tree_with_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[list[str]] = []

    def spawn(argv: list[str], **_options: object) -> _Spawned:
        ran.append(argv)
        return _Spawned()

    monkeypatch.setattr(claude_cli, "_spawn", spawn)
    monkeypatch.setenv("SYSTEMROOT", "C:\\Example")

    claude_cli._kill_windows(4242)

    [argv] = ran
    assert Path(argv[0]).name == "taskkill.exe"
    assert argv[1:] == ["/T", "/F", "/PID", "4242"]


@pytest.mark.parametrize(
    "answer", ["[]", "null", '"x"', "7", "true"], ids=["list", "null", "string", "int", "bool"]
)
def test_an_answer_that_is_not_an_object_is_reported_not_crashed_on(
    answer: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", answer)

    with pytest.raises(SummaryError, match=r"unexpected answer.*try again"):
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")


@pytest.mark.parametrize("mode", ["string_title", "list_summary"])
def test_a_title_or_summary_that_is_not_text_is_reported(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)

    with pytest.raises(SummaryError, match=r"unexpected answer.*try again"):
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")


def test_a_title_from_claude_is_one_clean_line(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    title = "Budget\n## Injected\x7f heading"
    reply = {"structured_output": {"title": title, "summary_markdown": "M"}}
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps(reply))

    assert (
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German").title
        == "Budget ## Injected heading"
    )


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (
            {"is_error": True, "result": "Budget spent", "structured_output": {"title": "T"}},
            r"could not summarize: Budget spent$",
        ),
        ({"is_error": True, "subtype": "error_max_turns"}, r"summarize: error_max_turns$"),
        ({"is_error": True}, r"could not summarize: no answer$"),
        ({"structured_output": {"title": "T", "summary_markdown": " "}}, "empty summary"),
    ],
    ids=["error-with-output", "subtype-only", "no-detail", "title-without-summary"],
)
def test_an_error_or_half_answer_is_reported(
    reply: dict[str, object], error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "raw")
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps(reply))

    with pytest.raises(SummaryError, match=error):
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")


@pytest.mark.parametrize("mode", ["raw", "crash"])
def test_long_error_details_are_cut_to_500_characters(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    monkeypatch.setenv("FAKE_CLAUDE_JSON", json.dumps({"is_error": True, "result": "q" * 600}))
    monkeypatch.setenv("FAKE_CLAUDE_STDERR", "q" * 600)

    with pytest.raises(SummaryError) as raised:
        ClaudeCli(FAKE, timeout_s=WAIT_S).summarize(TRANSCRIPT, "haiku", language="German")

    assert str(raised.value).count("q") == 500


def test_closing_the_app_leaves_a_claude_that_already_finished_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ended: list[int] = []
    monkeypatch.setattr(claude_cli, "_kill_tree", ended.append)
    cli = ClaudeCli(FAKE, timeout_s=WAIT_S)
    cli.summarize(TRANSCRIPT, "haiku", language="German")

    cli.shutdown()

    assert ended == []
