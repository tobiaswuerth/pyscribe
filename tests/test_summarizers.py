import json
import sys
from pathlib import Path
from typing import cast

import pytest
from fake_programs import put_on_path
from hang_guards import WAIT_S

from pyscribe.domain.summaries import SUMMARY_TOOLS, SummaryChoice, SummaryTool
from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import Runner
from pyscribe.summary.summarizers import Summarizers

HERE = Path(__file__).parent
FAKE_CLAUDE = HERE / "fake_claude.py"
FAKE_CLI_SCRIPT = HERE / "fake_cli.py"
FAKE_CLI = [sys.executable, str(FAKE_CLI_SCRIPT)]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


@pytest.fixture
def summarizers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Summarizers:
    programs = dict.fromkeys(("codex", "pi", "openclaw"), FAKE_CLI_SCRIPT) | {"claude": FAKE_CLAUDE}
    put_on_path(monkeypatch, tmp_path / "bin", programs)
    return Summarizers(Runner(timeout_s=WAIT_S))


def _argv(seen: Path) -> list[str]:
    return cast("list[str]", json.loads(seen.read_text(encoding="utf-8"))["argv"])


def test_claude_code_writes_the_notes_by_default(summarizers: Summarizers) -> None:
    assert summarizers.summarize(TRANSCRIPT, SummaryChoice(), language="German") == NOTES


@pytest.mark.parametrize(
    ("tool", "first"), [("codex", "exec"), ("pi", "--print"), ("openclaw", "agent")]
)
def test_the_chosen_tool_writes_the_notes(
    tool: SummaryTool,
    first: str,
    summarizers: Summarizers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    monkeypatch.setenv("FAKE_CLI_MODE", "json")
    choice = SummaryChoice(tool=tool, model="model-x")

    assert summarizers.summarize(TRANSCRIPT, choice, language="German") == NOTES
    argv = _argv(seen)
    assert argv[0] == first
    assert argv[argv.index("--model") + 1] == "model-x"


def test_the_users_own_command_writes_the_notes(
    summarizers: Summarizers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    line = " ".join(f'"{part}"' for part in FAKE_CLI) + " --mine"
    choice = SummaryChoice(tool="custom", command=line)

    assert summarizers.summarize(TRANSCRIPT, choice, language="German") == NOTES
    assert _argv(seen) == ["--mine"]


@pytest.mark.parametrize("tool", list(SUMMARY_TOOLS))
def test_closing_the_app_stops_every_summarizer(
    summarizers: Summarizers, tool: SummaryTool
) -> None:
    summarizers.shutdown()
    choice = SummaryChoice(tool=tool, command=" ".join(f'"{part}"' for part in FAKE_CLI))

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        summarizers.summarize(TRANSCRIPT, choice, language="")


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
    put_on_path(monkeypatch, tmp_path / "other", {"claude": FAKE_CLI_SCRIPT})
    summarizers = Summarizers(Runner(timeout_s=WAIT_S))

    summarizers.summarize(TRANSCRIPT, SummaryChoice(), language="German")

    argv = _argv(seen)
    assert argv[argv.index("--model") + 1] == "haiku"
    assert TRANSCRIPT in json.loads(seen.read_text(encoding="utf-8"))["stdin"]


@pytest.mark.parametrize("tool", list(SUMMARY_TOOLS))
def test_every_summarizer_runs_on_the_runner_it_is_given(
    tool: SummaryTool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    programs = dict.fromkeys(("claude", "codex", "pi", "openclaw"), FAKE_CLI_SCRIPT)
    put_on_path(monkeypatch, tmp_path / "bin", programs)
    command = " ".join(f'"{part}"' for part in FAKE_CLI)
    runner = Runner(timeout_s=WAIT_S)
    summarizers = Summarizers(runner)

    runner.shutdown()

    with pytest.raises(SummaryError, match="PyScribe is closing"):
        summarizers.summarize(TRANSCRIPT, SummaryChoice(tool=tool, command=command), language="")


@pytest.mark.parametrize("tool", ["pi", "custom"])
def test_the_transcript_reaches_the_chosen_summarizer(
    tool: SummaryTool, summarizers: Summarizers, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    command = " ".join(f'"{part}"' for part in FAKE_CLI)

    summarizers.summarize(TRANSCRIPT, SummaryChoice(tool=tool, command=command), language="")

    stdin = json.loads(seen.read_text(encoding="utf-8"))["stdin"]
    assert TRANSCRIPT in stdin


def test_summarizers_given_no_runner_run_on_their_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    put_on_path(monkeypatch, tmp_path / "bin", {"claude": FAKE_CLAUDE})
    summarizers = Summarizers()

    notes = summarizers.summarize(TRANSCRIPT, SummaryChoice(), language="German")

    assert notes.title == "Plan für Q1"


@pytest.mark.parametrize("tool", list(SUMMARY_TOOLS))
def test_every_summarizer_gets_the_context_after_the_transcript(
    tool: SummaryTool,
    summarizers: Summarizers,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    seen = tmp_path / "seen.json"
    for variable in ("FAKE_CLI_SEEN", "FAKE_CLAUDE_SEEN"):
        monkeypatch.setenv(variable, str(seen))
    monkeypatch.setenv("FAKE_CLI_MODE", "json")
    choice = SummaryChoice(tool=tool, command=" ".join(f'"{part}"' for part in FAKE_CLI))

    summarizers.summarize(TRANSCRIPT, choice, language="German", context="Anna: budget 40k")

    stdin = cast("str", json.loads(seen.read_text(encoding="utf-8"))["stdin"])
    assert stdin.endswith("</transcript>\n\n<context>\nAnna: budget 40k\n</context>\n")
