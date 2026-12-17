import csv
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fakes import TimesOutOnceRunning

from pyscribe.summary.claude_cli import ClaudeCli
from pyscribe.summary.prompt import SummaryError
from pyscribe.summary.runner import Runner

FAKE = [sys.executable, str(Path(__file__).with_name("fake_claude.py"))]


def _processes_since(start: float) -> str:
    query = (
        "Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,"
        "@{n='Age';e={[int]((Get-Date)-$_.CreationDate).TotalSeconds}},CommandLine | ConvertTo-Csv"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True, timeout=20
    ).stdout
    rows = list(csv.DictReader(io.StringIO(out)))
    young = time.monotonic() - start + 5
    return "\n".join(
        f"{r['ProcessId']} <- {r['ParentProcessId']} {r['Name']} age={r['Age']} {r['CommandLine'][:200]}"
        for r in rows
        if r.get("Age", "").lstrip("-").isdigit() and int(r["Age"]) <= young
    )


@pytest.mark.skipif(sys.platform != "win32", reason="probe")
@pytest.mark.parametrize("attempt", range(20))
def test_probe_pipes_close_once_the_job_ends(
    attempt: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    del attempt
    start = time.monotonic()
    started = tmp_path / "started"
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "hang")
    monkeypatch.setenv("FAKE_CLAUDE_STARTED", str(started))
    from pyscribe.summary.process_tree import load_win32_jobs

    jobs = load_win32_jobs()
    jobs.output_wait_s = 1.0
    wait = TimesOutOnceRunning(started)
    with pytest.raises(SummaryError):
        ClaudeCli(FAKE, runner=Runner(timeout_s=90, wait=wait, jobs=jobs)).summarize(
            "x", "haiku", language="German"
        )
    ended = wait.program_ends()
    time.sleep(2)
    readers = [
        t for t in threading.enumerate() if t.is_alive() and "_read" in repr(getattr(t, "_target", ""))
    ]
    if readers:
        pytest.fail(
            f"PROBE worker={os.getpid()} program_ended={ended} readers={len(readers)} "
            f"after={time.monotonic() - start:.1f}s\n{_processes_since(start)}"
        )
