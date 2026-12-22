import json
import logging
import shutil
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import override

import pytest
from hang_guards import WAIT_S

from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.process_tree import Done
from pyscribe.summary.prompt import Notes
from pyscribe.summary.runner import Runner
from pyscribe.summary.tools import PI, CommandTool, CustomCommand

TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")
FAKE_CLI = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
FAKE_CLAUDE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]
ANSWER = b"# Plan f\xc3\xbcr Q1\n\n## Summary\n\n\xc3\x9cbersicht.\n"
CLAUDE_ANSWER = json.dumps(
    {"structured_output": {"title": NOTES.title, "summary_markdown": NOTES.markdown}}
).encode()


def _tool(runner: Runner) -> Notes:
    return CommandTool(runner, PI, FAKE_CLI).summarize(TRANSCRIPT, "", language="German")


def _claude(runner: Runner) -> Notes:
    return ClaudeCli(FAKE_CLAUDE, runner=runner).summarize(TRANSCRIPT, "haiku", language="German")


@pytest.mark.parametrize("summarize", [_tool, _claude], ids=["tool", "claude"])
def test_a_scratch_folder_that_cannot_be_removed_does_not_lose_the_summary(
    summarize: Callable[[Runner], Notes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    remove = shutil.rmtree

    def held_by_a_scanner(path: Path) -> None:
        remove(path)
        msg = "[WinError 32] The process cannot access the file"
        raise PermissionError(msg)

    monkeypatch.setattr(shutil, "rmtree", held_by_a_scanner)

    with caplog.at_level(logging.WARNING):
        notes = summarize(Runner(timeout_s=WAIT_S))

    assert notes == NOTES
    assert "Could not remove" in caplog.text
    assert "WinError 32" in caplog.text


class _Recording(Runner):
    def __init__(self, answer: bytes = ANSWER) -> None:
        super().__init__()
        self.argv: list[str] = []
        self.cwd = Path()
        self.cwd_existed = False
        self._answer = answer

    @override
    def run(
        self, argv: Sequence[str], data: bytes, *, cwd: str, env: dict[str, str] | None, label: str
    ) -> Done:
        self.argv = list(argv)
        self.cwd = Path(cwd)
        self.cwd_existed = self.cwd.is_dir()
        return Done(0, self._answer, b"")


@pytest.mark.parametrize(
    ("summarize", "answer"),
    [(_tool, ANSWER), (_claude, CLAUDE_ANSWER)],
    ids=["tool", "claude"],
)
def test_a_summary_runs_in_a_folder_of_its_own_that_is_removed_afterwards(
    summarize: Callable[[Runner], Notes], answer: bytes
) -> None:
    runner = _Recording(answer)

    assert summarize(runner) == NOTES

    assert runner.cwd_existed
    assert not runner.cwd.exists()


@pytest.mark.parametrize("program", ["./summarize.sh", "tools/sum.py", "../summarize.sh"])
def test_a_custom_command_given_as_a_relative_path_runs_from_pyscribes_own_folder(
    program: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    runner = _Recording()

    notes = CustomCommand(runner, f"{program} --flag").summarize(TRANSCRIPT, language="German")

    assert notes == NOTES
    assert runner.argv[1:] == ["--flag"]
    assert Path(runner.argv[0]).is_absolute()
    assert Path(runner.argv[0]) == (Path.cwd() / program).absolute()


def test_a_custom_command_given_as_an_absolute_path_stays_as_it_is(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    program = Path(sys.executable)
    runner = _Recording()

    CustomCommand(runner, f'"{program}"').summarize(TRANSCRIPT, language="")

    assert runner.argv == [str(program)]
