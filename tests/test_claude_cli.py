import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pyscribe.summary import claude_cli
from pyscribe.summary.claude_cli import ClaudeCli, Notes, SummaryError

FAKE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"


def test_returns_the_title_and_markdown_claude_wrote() -> None:
    assert ClaudeCli(FAKE).summarize(TRANSCRIPT, "haiku") == Notes(
        title="Plan für Q1", markdown="## Summary\n\nÜbersicht."
    )


def test_runs_as_isolated_text_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}
    real_notes = claude_cli._notes

    def capture(done: subprocess.CompletedProcess[bytes]) -> Notes:
        seen.update(json.loads(json.loads(done.stdout)["result"]))
        return real_notes(done)

    monkeypatch.setattr(claude_cli, "_notes", capture)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture-key")  # would bill an API account instead
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("project instructions", encoding="utf-8")

    ClaudeCli(FAKE).summarize(TRANSCRIPT, "sonnet")

    argv = seen["argv"]
    assert isinstance(argv, list)
    assert argv[argv.index("--model") + 1] == "sonnet"
    assert argv[argv.index("--tools") + 1] == ""
    assert {"--strict-mcp-config", "--no-session-persistence", "--json-schema"} <= set(argv)
    assert seen["cwd_entries"] == []  # an empty folder: no CLAUDE.md or settings apply
    assert seen["api_key_set"] is False
    assert seen["first_line"] == TRANSCRIPT.strip()  # the transcript went in as UTF-8 on stdin


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("not_logged_in", r"Not logged in.*Install Claude Code"),
        ("empty", "empty summary"),
        ("crash", r"exit code 3.*fatal error"),
    ],
)
def test_failures_say_what_happened(mode: str, error: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)

    with pytest.raises(SummaryError, match=error):
        ClaudeCli(FAKE).summarize(TRANSCRIPT, "haiku")


def test_a_missing_claude_command_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(SummaryError, match=r"not found.*Install Claude Code"):
        ClaudeCli().summarize(TRANSCRIPT, "haiku")
