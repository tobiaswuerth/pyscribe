import logging
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from app_harness import log_into
from engine_fakes import Ends, StubbornProcess
from engine_targets import LONG, RECORDS, STAMPED, THREADS
from jobs_harness import events_until_finished

from pyscribe import app as app_module
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Progress
from pyscribe.engine.logs import Logged, ToParent
from pyscribe.engine.process import KILL_TIMEOUT_S, EngineHost, EngineJob

REQUEST = EngineRequest(tracks=("a.flac",), options=TranscriptionOptions())
ENGINE = "pyscribe-engine"


@pytest.fixture(autouse=True)
def _log_into_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with log_into(tmp_path, monkeypatch):
        yield


def _job(target: str) -> list[EngineEvent]:
    host = EngineHost(f"engine_targets:{target}")
    try:
        return events_until_finished(host.start(REQUEST))
    finally:
        host.close()


def test_what_the_libraries_in_the_engine_warn_reaches_the_apps_log_with_its_time_and_process(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "pyscribe.log"
    app_module.configure_logging(log_file)

    events = _job("log_then_echo")

    logged = log_file.read_text("utf-8")
    stamped = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(STAMPED)) + ",500"
    assert (
        f"{stamped} {ENGINE} WARNING example.library: Fell back to the processor for Grüezi.flac"
        in logged
    )
    assert re.search(
        rf"^\S+ \S+ {ENGINE} WARNING py\.warnings: \S*engine_targets\.py:\d+: "
        r"RuntimeWarning: Mean of empty slice$",
        logged,
        re.MULTILINE,
    )
    assert f" {ENGINE} ERROR example.library: The model file is damaged\n" in logged
    assert "Processing audio" not in logged
    assert isinstance(events[-1], Done)


def test_records_from_many_engine_threads_arrive_whole_beside_the_progress_of_the_job(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        events = _job("log_from_threads")

    forwarded = [(r.name, r.getMessage()) for r in caplog.records if r.processName == ENGINE]
    assert sorted(forwarded) == sorted(
        (f"thread.{thread}", f"record {record} {LONG}")
        for thread in range(THREADS)
        for record in range(RECORDS)
    )
    assert len([e for e in events if isinstance(e, Progress)]) == RECORDS + 1
    assert isinstance(events[-1], Done)


def _gone(logged: Logged) -> None:
    del logged
    msg = "The pipe is being closed"
    raise BrokenPipeError(msg)


@pytest.mark.parametrize(
    ("message", "args", "send", "said"),
    [
        ("Fell back", (), _gone, "The pipe is being closed"),
        ("Fell back for %d files", ("some",), list[Logged]().append, "format: a real number"),
    ],
    ids=["the pipe is gone", "a faulty log call"],
)
def test_a_record_that_cannot_be_passed_on_does_not_fail_the_code_that_logs_it(
    capsys: pytest.CaptureFixture[str],
    message: str,
    args: tuple[object, ...],
    send: Callable[[Logged], None],
    said: str,
) -> None:
    record = logging.makeLogRecord(
        {"name": "example.library", "levelno": logging.WARNING, "msg": message, "args": args}
    )

    ToParent(send).handle(record)

    error = capsys.readouterr().err
    assert "--- Logging error ---" in error
    assert said in error


class _TimedPipe:
    """Records arrive at the times given; waiting for one moves the pipe's clock."""

    def __init__(self, arrivals: list[tuple[float, Logged]]) -> None:
        self.now = 0.0
        self._arrivals = arrivals

    def send(self, item: str, /) -> None:
        del item

    def poll(self, timeout: float, /) -> bool:
        if self._arrivals and self._arrivals[0][0] <= self.now + timeout:
            self.now = max(self.now, self._arrivals[0][0])
            return True
        self.now += timeout
        return False

    def recv(self) -> EngineEvent | Logged:
        return self._arrivals.pop(0)[1]

    def close(self) -> None:
        return None


def test_a_record_that_ends_a_wait_ends_the_jobs_wait_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    record = Logged("example.library", logging.ERROR, "Fell back", 0.0, 0.0, ENGINE)
    pipe = _TimedPipe([(4.0, record)])
    job = EngineJob(process._Engine(StubbornProcess(), Ends(), pipe), KILL_TIMEOUT_S)

    assert job.poll(5.0) is None

    assert pipe.now == 4.0
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(logging.ERROR, "Fell back")]
