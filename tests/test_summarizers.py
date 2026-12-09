"""The summarizer the settings choose: Claude Code, a preset tool, or the user's own command."""

import json
import sys
from pathlib import Path
from typing import cast

import pytest
from fakes import WAIT_S

from pyscribe.domain.summaries import SummaryChoice, SummaryTool
from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import Runner
from pyscribe.summary.summarizers import Summarizers

HERE = Path(__file__).parent
FAKE_CLAUDE = [sys.executable, str(HERE / "fake_claude.py")]
FAKE_CLI = [sys.executable, str(HERE / "fake_cli.py")]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


def _summarizers() -> Summarizers:
    commands: dict[SummaryTool, list[str]] = {
        "claude": FAKE_CLAUDE,
        "codex": FAKE_CLI,
        "pi": FAKE_CLI,
        "openclaw": FAKE_CLI,
    }
    return Summarizers(Runner(timeout_s=WAIT_S), commands)


def _argv(seen: Path) -> list[str]:
    return cast("list[str]", json.loads(seen.read_text(encoding="utf-8"))["argv"])


def test_claude_code_writes_the_notes_by_default() -> None:
    assert _summarizers().summarize(TRANSCRIPT, SummaryChoice(), language="German") == NOTES


@pytest.mark.parametrize(
    ("tool", "first"), [("codex", "exec"), ("pi", "--print"), ("openclaw", "agent")]
)
def test_the_chosen_tool_writes_the_notes(
    tool: SummaryTool, first: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    monkeypatch.setenv("FAKE_CLI_MODE", "json")
    choice = SummaryChoice(tool=tool, model="model-x")

    assert _summarizers().summarize(TRANSCRIPT, choice, language="German") == NOTES
    argv = _argv(seen)
    assert argv[0] == first
    assert argv[argv.index("--model") + 1] == "model-x"


def test_the_users_own_command_writes_the_notes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    line = " ".join(f'"{part}"' for part in FAKE_CLI) + " --mine"
    choice = SummaryChoice(tool="custom", command=line)

    assert _summarizers().summarize(TRANSCRIPT, choice, language="German") == NOTES
    assert _argv(seen) == ["--mine"]


def test_closing_the_app_stops_every_summarizer() -> None:
    summarizers = _summarizers()

    summarizers.shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        summarizers.summarize(TRANSCRIPT, SummaryChoice(tool="pi"), language="")


@pytest.mark.parametrize(
    ("choice", "credit"),
    [
        (SummaryChoice(), "haiku"),
        (SummaryChoice(model="sonnet"), "sonnet"),
        (SummaryChoice(tool="codex"), "Codex"),
        (SummaryChoice(tool="pi", model="anthropic/sonnet"), "Pi (anthropic/sonnet)"),
        (SummaryChoice(tool="custom", command="x --y"), "your own command"),
    ],
)
def test_a_summary_credits_what_wrote_it(choice: SummaryChoice, credit: str) -> None:
    assert choice.credit() == credit


def test_claude_code_gets_haiku_unless_another_model_is_chosen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    monkeypatch.setenv("FAKE_CLI_MODE", "claude")
    summarizers = Summarizers(Runner(timeout_s=WAIT_S), {"claude": FAKE_CLI})

    summarizers.summarize(TRANSCRIPT, SummaryChoice(), language="German")

    argv = _argv(seen)
    assert argv[argv.index("--model") + 1] == "haiku"
    assert TRANSCRIPT in json.loads(seen.read_text(encoding="utf-8"))["stdin"]


def test_every_summarizer_runs_on_the_runner_it_is_given() -> None:
    runner = Runner(timeout_s=WAIT_S)
    summarizers = Summarizers(runner, {"pi": FAKE_CLI})

    runner.shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        summarizers.summarize(TRANSCRIPT, SummaryChoice(tool="pi"), language="")


@pytest.mark.parametrize("tool", ["pi", "custom"])
def test_the_transcript_reaches_the_chosen_summarizer(
    tool: SummaryTool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    command = " ".join(f'"{part}"' for part in FAKE_CLI)

    _summarizers().summarize(TRANSCRIPT, SummaryChoice(tool=tool, command=command), language="")

    stdin = json.loads(seen.read_text(encoding="utf-8"))["stdin"]
    assert TRANSCRIPT in stdin


def test_summarizers_given_no_runner_run_on_their_own() -> None:
    summarizers = Summarizers(commands={"claude": FAKE_CLAUDE})

    notes = summarizers.summarize(TRANSCRIPT, SummaryChoice(), language="German")

    assert notes.title == "Plan für Q1"
