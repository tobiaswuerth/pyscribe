import subprocess
import sys
import threading
from pathlib import Path

import pytest
from fakes import FakeJobs, LeavesBehind
from hang_guards import WAIT_S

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
    left = LeavesBehind(_leaving(monkeypatch, tmp_path, "detached"))

    notes = CommandTool(Runner(timeout_s=WAIT_S, wait=left), PI, FAKE).summarize(
        TRANSCRIPT, "", language=""
    )

    assert notes == NOTES
    assert left.watched().ends()


def test_a_process_left_holding_the_output_does_not_hold_up_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    left = LeavesBehind(_leaving(monkeypatch, tmp_path, "holding"))

    notes = CommandTool(Runner(timeout_s=WAIT_S, wait=left), PI, FAKE).summarize(
        TRANSCRIPT, "", language=""
    )

    assert notes == NOTES
    assert left.watched().ends()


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
    left = LeavesBehind(_leaving(monkeypatch, tmp_path, "holding"))
    runner = Runner(timeout_s=WAIT_S, jobs=FakeJobs(output_wait_s=0.0), wait=left)

    try:
        with pytest.raises(SummaryError, match=r"^Pi ended, but something it started kept its"):
            CommandTool(runner, PI, FAKE).summarize(TRANSCRIPT, "", language="")
    finally:
        left.watched().end()
        assert left.watched().ends()


def test_closing_the_app_says_so_also_while_something_holds_the_output_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    left = LeavesBehind(_leaving(monkeypatch, tmp_path, "holding"))

    def closes_meanwhile(process: subprocess.Popen[bytes], timeout_s: float) -> int:
        returncode = left(process, timeout_s)
        runner.shutdown()
        return returncode

    runner = Runner(timeout_s=WAIT_S, jobs=FakeJobs(output_wait_s=0.0), wait=closes_meanwhile)

    try:
        with pytest.raises(SummaryError, match=r"^PyScribe is closing"):
            CommandTool(runner, PI, FAKE).summarize(TRANSCRIPT, "", language="")
    finally:
        left.watched().end()
        assert left.watched().ends()


def test_no_thread_reads_on_once_the_output_was_held_open_past_the_wait(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    left = LeavesBehind(_leaving(monkeypatch, tmp_path, "holding"))
    runner = Runner(timeout_s=WAIT_S, jobs=FakeJobs(output_wait_s=0.0), wait=left)
    before = set(threading.enumerate())

    try:
        with pytest.raises(SummaryError, match=r"kept its answer open"):
            CommandTool(runner, PI, FAKE).summarize(TRANSCRIPT, "", language="")
        reading = [t.name for t in set(threading.enumerate()) - before if t.is_alive()]
    finally:
        left.watched().end()
        assert left.watched().ends()

    assert reading == []
