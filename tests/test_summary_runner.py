import os
import signal
import sys
from pathlib import Path

import pytest
from fakes import FakeJobs
from hang_guards import WAIT_S, process_ends

from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import OUTPUT_LIMIT, Runner
from pyscribe.summary.tools import PI, CommandTool, CustomCommand

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")


def _leaving(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, how: str) -> Path:
    pid_file = tmp_path / "left.pid"
    monkeypatch.setenv("FAKE_CLI_LEAVE", how)
    monkeypatch.setenv("FAKE_CLI_LEAVE_PID", str(pid_file))
    return pid_file


def test_a_process_left_behind_does_not_lose_the_summary_and_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """As a tool's background update check would, started in the folder the tool runs in."""
    pid_file = _leaving(monkeypatch, tmp_path, "detached")

    notes = CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")

    assert notes == NOTES
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert process_ends(pid)


def test_a_process_left_holding_the_output_does_not_hold_up_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = _leaving(monkeypatch, tmp_path, "holding")

    notes = CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")

    assert notes == NOTES
    pid = int(pid_file.read_text(encoding="utf-8"))
    assert process_ends(pid)


def test_an_answer_longer_than_any_summary_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "flood")

    with pytest.raises(SummaryError, match=rf"Pi answered with more than {OUTPUT_LIMIT >> 20} MB"):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")


@pytest.mark.parametrize("missing", ["missing.exe", "no-folder/tool"])
def test_a_command_that_cannot_start_says_so(missing: str, tmp_path: Path) -> None:
    line = f'"{tmp_path / missing}" --fast'

    with pytest.raises(SummaryError, match="Your command could not be started"):
        CustomCommand(Runner(timeout_s=WAIT_S), line).summarize(TRANSCRIPT, language="")


def test_an_answer_held_open_past_the_wait_says_so_instead_of_being_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = _leaving(monkeypatch, tmp_path, "holding")
    runner = Runner(timeout_s=WAIT_S, jobs=FakeJobs(output_wait_s=0.0))

    try:
        with pytest.raises(SummaryError, match=r"^Pi ended, but something it started kept its"):
            CommandTool(runner, PI, FAKE).summarize(TRANSCRIPT, "", language="")
    finally:
        pid = int(pid_file.read_text(encoding="utf-8"))
        os.kill(pid, signal.SIGTERM)
        assert process_ends(pid)
