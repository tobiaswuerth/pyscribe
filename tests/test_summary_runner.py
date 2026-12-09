"""A summarizer's processes end with its run: none is left to lose the answer or hold it up."""

import ctypes
import os
import sys
import time
from pathlib import Path

import pytest
from fakes import WAIT_S, wait_until

from pyscribe.summary.prompt import Notes, SummaryError
from pyscribe.summary.runner import OUTPUT_LIMIT, Runner
from pyscribe.summary.tools import PI, CommandTool, CustomCommand

FAKE = [sys.executable, str(Path(__file__).with_name("fake_cli.py"))]
TRANSCRIPT = "[00:00:01] Speaker 1: Grüezi, wir planen das Example-Projekt.\n"
NOTES = Notes(title="Plan für Q1", markdown="## Summary\n\nÜbersicht.")
_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259


def _alive(pid: int) -> bool:
    if os.name == "nt":
        kernel32 = ctypes.CDLL("kernel32")
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        handle = kernel32.OpenProcess(_QUERY_LIMITED_INFORMATION, 0, pid)
        if not handle:
            return False
        code = ctypes.c_uint32()
        kernel32.GetExitCodeProcess(handle, ctypes.pointer(code))
        kernel32.CloseHandle(handle)
        return code.value == _STILL_ACTIVE
    try:
        os.kill(pid, 0)  # no signal: only whether the process is there
    except ProcessLookupError:
        return False
    return not _zombie(pid)


def _zombie(pid: int) -> bool:
    """Whether the process ended and waits to be reaped; Linux says, macOS has no /proc."""
    try:
        return ") Z " in Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:  # no /proc, or the process went meanwhile
        return False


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
    wait_until(lambda: not _alive(pid))


def test_a_process_left_holding_the_output_does_not_hold_up_the_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pid_file = _leaving(monkeypatch, tmp_path, "holding")
    started = time.monotonic()

    notes = CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")

    assert notes == NOTES
    assert time.monotonic() - started < WAIT_S / 2  # it sleeps for 30 s
    pid = int(pid_file.read_text(encoding="utf-8"))
    wait_until(lambda: not _alive(pid))


def test_an_answer_longer_than_any_summary_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_CLI_MODE", "flood")

    with pytest.raises(SummaryError, match=rf"Pi answered with more than {OUTPUT_LIMIT >> 20} MB"):
        CommandTool(Runner(timeout_s=WAIT_S), PI, FAKE).summarize(TRANSCRIPT, "", language="")


@pytest.mark.parametrize("missing", ["missing.exe", "no-folder/tool"])
def test_a_command_that_cannot_start_says_so(missing: str, tmp_path: Path) -> None:
    line = f'"{tmp_path / missing}" --fast'

    with pytest.raises(SummaryError, match="Your command could not be started"):
        CustomCommand(Runner(timeout_s=WAIT_S), line).summarize(TRANSCRIPT, language="")
