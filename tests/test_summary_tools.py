import json
import os
import sys
import threading
from pathlib import Path
from typing import cast

import pytest
from fakes import TimesOutOnceRunning
from hang_guards import WAIT_S, guarded, joined, watched_once_written

from pyscribe.summary.prompt import ANSWER_FORMAT, SCHEMA, SYSTEM_PROMPT, Notes, SummaryError
from pyscribe.summary.runner import Runner
from pyscribe.summary.tools import (
    CODEX,
    OPENCLAW,
    PI,
    CommandTool,
    CustomCommand,
    Preset,
)

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


def _seen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    seen = tmp_path / "seen.json"
    monkeypatch.setenv("FAKE_CLI_SEEN", str(seen))
    return seen


def _read(seen: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads(seen.read_text(encoding="utf-8")))


def _argv(seen: Path) -> list[str]:
    return cast("list[str]", _read(seen)["argv"])


def test_codex_runs_read_only_with_every_tool_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)
    monkeypatch.setenv("FAKE_CLI_MODE", "json")

    notes = CommandTool(Runner(timeout_s=WAIT_S), CODEX, FAKE).summarize(
        TRANSCRIPT, "", language="German"
    )

    assert notes == NOTES
    argv = _argv(seen)
    assert argv[:3] == ["exec", "--sandbox", "read-only"]
    assert {"--ephemeral", "--ignore-user-config", "--ignore-rules"} <= set(argv)
    disabled = {argv[n + 1] for n, part in enumerate(argv) if part == "--disable"}
    assert {
        "shell_tool",
        "unified_exec",
        "code_mode_host",
        "browser_use",
        "computer_use",
    } <= disabled
    assert argv[argv.index("-c") + 1] == 'web_search="disabled"'
    assert argv[-1] == "-"
    files = cast("dict[str, str]", _read(seen)["files"])
    assert json.loads(files[argv[argv.index("--output-schema") + 1]]) == SCHEMA
    assert "--model" not in argv


def test_pi_runs_with_every_tool_extension_and_context_file_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)

    notes = CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(
        TRANSCRIPT, "", language="German"
    )

    assert notes == NOTES
    argv = _argv(seen)
    assert {
        "--print",
        "--no-tools",
        "--no-extensions",
        "--no-mcp",
        "--no-skills",
        "--no-prompt-templates",
        "--no-context-files",
        "--no-session",
        "--no-approve",
    } <= set(argv)
    files = cast("dict[str, str]", _read(seen)["files"])
    assert files == {argv[argv.index("--system-prompt") + 1]: SYSTEM_PROMPT}


def test_openclaw_runs_with_every_tool_skill_and_workspace_file_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)

    notes = CommandTool(Runner(timeout_s=WAIT_S), OPENCLAW, FAKE).summarize(
        TRANSCRIPT, "", language=""
    )

    assert notes == NOTES
    argv = _argv(seen)
    assert argv[:4] == ["agent", "exec", "--message-file", "-"]
    override = json.loads(argv[argv.index("--config-override") + 1])
    assert override == {
        "tools": {"deny": ["*"]},
        "agents": {"defaults": {"contextInjection": "never", "skills": []}},
    }
    assert _read(seen)["files"] == {}


@pytest.mark.parametrize("preset", [CODEX, PI, OPENCLAW], ids=lambda p: p.program)
def test_the_transcript_and_instructions_go_in_on_stdin_alone(
    preset: Preset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)
    monkeypatch.setenv("FAKE_CLI_MODE", "json")

    CommandTool(Runner(timeout_s=WAIT_S), preset, FAKE).summarize(TRANSCRIPT, "", language="German")

    stdin = cast("str", _read(seen)["stdin"])
    assert TRANSCRIPT in stdin
    assert "Write notes in German" in stdin
    assert "# " in stdin
    instructions = ("Grüezi", "Write notes in", SYSTEM_PROMPT[:40], ANSWER_FORMAT[:40])
    assert not [part for part in _argv(seen) if any(text in part for text in instructions)]


@pytest.mark.parametrize("preset", [CODEX, PI, OPENCLAW], ids=lambda p: p.program)
def test_a_model_is_passed_on(
    preset: Preset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)
    monkeypatch.setenv("FAKE_CLI_MODE", "json")

    CommandTool(Runner(timeout_s=WAIT_S), preset, FAKE).summarize(
        TRANSCRIPT, "provider/model_1.5:high", language="German"
    )

    argv = _argv(seen)
    assert argv[argv.index("--model") + 1] == "provider/model_1.5:high"


@pytest.mark.parametrize("model", ["gpt & calc", "a b", "x;y", "m|n", "%PATH%", "é"])
def test_a_model_name_with_other_characters_is_refused_before_anything_runs(
    model: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)

    with pytest.raises(SummaryError, match="model name"):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(
            TRANSCRIPT, model, language="German"
        )

    assert not seen.exists()


@pytest.mark.parametrize("mode", ["markdown", "json", "preamble", "fenced"])
def test_notes_are_read_as_markdown_or_json(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", mode)

    assert (
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")
        == NOTES
    )


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("untitled", r"Pi answered without a title, which comes first as a '# ' heading: ## Sum"),
        ("empty", r"Pi returned an empty summary; try again\."),
        ("crash", r"Pi failed \(exit code 3\): fatal: not logged in$"),
    ],
)
def test_a_failed_or_unusable_answer_is_reported(
    mode: str, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", mode)

    with pytest.raises(SummaryError, match=error):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")


def test_a_codex_without_an_answer_file_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "json")
    plain = [sys.executable, "-c", "import sys; sys.stdin.read()"]

    with pytest.raises(SummaryError, match=r"Codex wrote no answer; try again\."):
        CommandTool(Runner(timeout_s=WAIT_S), CODEX, plain).summarize(TRANSCRIPT, "", language="")


@pytest.mark.parametrize(("preset", "install"), [(CODEX, "npm"), (PI, "pi.dev"), (OPENCLAW, "npm")])
def test_a_missing_program_says_how_to_install_it(
    preset: Preset, install: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")

    with pytest.raises(
        SummaryError, match=rf"The `{preset.program}` command was not found\..*{install}"
    ):
        CommandTool(Runner(timeout_s=WAIT_S), preset).summarize(TRANSCRIPT, "", language="")


def test_a_tool_that_takes_too_long_is_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLI_MODE", "hang")
    monkeypatch.setenv("FAKE_CLI_STARTED", str(started))
    wait = TimesOutOnceRunning(started)
    tool = CommandTool(Runner(timeout_s=60, wait=wait), OPENCLAW, FAKE)

    with pytest.raises(SummaryError, match=r"OpenClaw did not answer within"):
        guarded(lambda: tool.summarize(TRANSCRIPT, "", language=""), raising=SummaryError)

    assert wait.program_ends()


def test_closing_the_app_ends_a_running_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLI_MODE", "hang")
    monkeypatch.setenv("FAKE_CLI_STARTED", str(started))
    runner = Runner(timeout_s=2 * WAIT_S)
    errors: list[SummaryError] = []

    def summarize() -> None:
        try:
            CommandTool(runner, CODEX, FAKE).summarize(TRANSCRIPT, "", language="")
        except SummaryError as error:
            errors.append(error)

    worker = threading.Thread(target=summarize)
    worker.start()
    program = watched_once_written(started)
    runner.shutdown()
    joined(worker)
    assert program.ends()
    [error] = errors
    assert "PyScribe is closing" in str(error)


def _quoted(path: str) -> str:
    return f'"{path}"'


def test_a_custom_command_gets_the_whole_prompt_on_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)
    line = " ".join([*map(_quoted, FAKE), "--flag", '"two words"'])

    notes = CustomCommand(Runner(timeout_s=WAIT_S), line).summarize(TRANSCRIPT, language="German")

    assert notes == NOTES
    assert _argv(seen) == ["--flag", "two words"]
    stdin = cast("str", _read(seen)["stdin"])
    assert stdin.startswith(SYSTEM_PROMPT)
    assert TRANSCRIPT in stdin
    assert _read(seen)["files"] == {}


def test_a_custom_command_found_on_the_path_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    python, fake = sys.executable, FAKE[1]
    if os.name == "nt":
        (folder / "my-summarizer.cmd").write_text(f'@"{python}" "{fake}" %*\r\n', encoding="utf-8")
    else:
        shim = folder / "my-summarizer"
        shim.write_text(f'#!/bin/sh\nexec "{python}" "{fake}" "$@"\n', encoding="utf-8")
        shim.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))

    assert (
        CustomCommand(Runner(timeout_s=WAIT_S), "my-summarizer").summarize(TRANSCRIPT, language="")
        == NOTES
    )


@pytest.mark.parametrize("line", ["", "   ", 'unclosed "quote'])
def test_a_custom_command_that_cannot_run_says_what_to_fix(line: str) -> None:
    with pytest.raises(SummaryError, match="custom command"):
        CustomCommand(Runner(timeout_s=WAIT_S), line).summarize(TRANSCRIPT, language="")


def test_a_custom_command_that_is_not_there_is_named() -> None:
    with pytest.raises(SummaryError, match=r"The `no-such-summarizer` command was not found\."):
        CustomCommand(Runner(timeout_s=WAIT_S), "no-such-summarizer --x").summarize(
            TRANSCRIPT, language=""
        )


def test_a_tool_without_a_system_prompt_of_its_own_gets_it_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = _seen(monkeypatch, tmp_path)
    monkeypatch.setenv("FAKE_CLI_MODE", "json")

    CommandTool(Runner(timeout_s=WAIT_S), CODEX, FAKE).summarize(TRANSCRIPT, "", language="German")
    assert cast("str", _read(seen)["stdin"]).startswith(SYSTEM_PROMPT)
    CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="German")
    stdin = cast("str", _read(seen)["stdin"])
    assert SYSTEM_PROMPT not in stdin
    assert stdin.startswith("Answer with the notes alone")
    assert "for the transcript below" in stdin


def test_a_custom_command_that_fails_is_named_as_yours(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "crash")
    line = " ".join(f'"{part}"' for part in FAKE)

    with pytest.raises(SummaryError, match=r"^Your command failed \(exit code 3\): fatal"):
        CustomCommand(Runner(timeout_s=WAIT_S), line).summarize(TRANSCRIPT, language="")


def test_an_empty_custom_command_says_where_to_enter_it() -> None:
    with pytest.raises(
        SummaryError, match=r"^Enter the custom command to summarize with in the settings first\.$"
    ):
        CustomCommand(Runner(timeout_s=WAIT_S), " ").summarize(TRANSCRIPT, language="")


def test_a_custom_command_not_found_says_to_correct_it() -> None:
    with pytest.raises(
        SummaryError,
        match=r"^The `no-such-summarizer` command was not found\. Correct the custom command "
        r"in the settings\.$",
    ):
        CustomCommand(Runner(timeout_s=WAIT_S), "no-such-summarizer").summarize(
            TRANSCRIPT, language=""
        )


def test_a_codex_answer_without_notes_is_named_as_codex(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "empty")

    with pytest.raises(SummaryError, match=r"^Codex returned an empty summary; try again\.$"):
        CommandTool(Runner(timeout_s=WAIT_S), CODEX, FAKE).summarize(TRANSCRIPT, "", language="")


def test_a_model_name_refused_says_why_in_full() -> None:
    with pytest.raises(
        SummaryError,
        match=r"^The model name 'a b' is not a plain name: use letters, digits and \. _ : / @ \+ - "
        r"only, and do not start it with '-'\.$",
    ):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "a b", language="")


@pytest.mark.parametrize("preset", [PI, CODEX], ids=["standard-output", "answer-file"])
def test_an_answer_that_is_no_utf_8_is_read_with_its_broken_letters_marked(
    preset: Preset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "garbled")

    notes = CommandTool(Runner(timeout_s=WAIT_S), preset, FAKE).summarize(
        TRANSCRIPT, "", language="German"
    )

    assert notes == Notes("Plan f\ufffdr Q1", "## Summary\n\nÜbersicht.")


@pytest.mark.parametrize("stream", ["stderr", "stdout"])
def test_an_error_that_is_no_utf_8_is_still_reported(
    stream: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "garbled_crash")
    monkeypatch.setenv("FAKE_CLI_STREAM", stream)

    with pytest.raises(SummaryError, match=r"^Pi failed \(exit code 3\): fatal: \ufffd$"):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")


def test_a_transcript_with_a_broken_character_is_still_summarized() -> None:
    broken = TRANSCRIPT + "[00:00:09] Speaker 2: \ud800\n"

    notes = CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(broken, "", language="")

    assert notes == NOTES
