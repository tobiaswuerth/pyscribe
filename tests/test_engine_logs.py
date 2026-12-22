import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from multiprocessing.context import SpawnProcess
from pathlib import Path

import pytest
from app_harness import log_into
from engine_fakes import Ends, StubbornProcess, TimedPipe
from engine_targets import (
    LONG,
    RECORDS,
    STAMPED,
    STRAGGLER,
    THREADS,
    echo,
    flood_after_the_job,
    flood_during_the_job,
)
from hang_guards import IMPATIENT_S, POLL_S, WAIT_S, joined, threads_end, wait_until
from jobs_harness import events_until_finished

from pyscribe import app as app_module
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine import process
from pyscribe.engine.api import Done, EngineEvent, EngineRequest, Failed, Progress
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


def _engine(engine: SpawnProcess, pipe: TimedPipe) -> process._Engine:
    return process._Engine(engine, Ends(), pipe, clock=pipe.clock)


def _record(message: str, level: int = logging.WARNING) -> Logged:
    return Logged("example.library", level, message, 0.0, 0.0, ENGINE)


def test_a_record_that_ends_a_wait_ends_the_jobs_wait_too(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipe = TimedPipe([(4.0, _record("Fell back", logging.ERROR))])
    job = EngineJob(_engine(StubbornProcess(), pipe), KILL_TIMEOUT_S)

    assert job.poll(WAIT_S) is None

    assert pipe.now == 4.0
    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [(logging.ERROR, "Fell back")]


def test_records_that_keep_coming_keep_no_job_waiting_past_its_wait(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipe = TimedPipe([(0.0, _record("Still busy"))] * 1000, reading_s=0.25)
    job = EngineJob(_engine(StubbornProcess(), pipe), KILL_TIMEOUT_S)

    assert job.poll(WAIT_S) is None

    assert pipe.now == WAIT_S
    assert [r.getMessage() for r in caplog.records] == ["Still busy"] * round(WAIT_S / 0.25)


def test_records_sent_while_the_engine_ends_are_logged_and_its_end_waits_no_longer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipe = TimedPipe([(1.0, _record("Saving the cache"))])

    _engine(StubbornProcess(), pipe).end(5.0)

    assert pipe.now == 5.0
    assert [r.getMessage() for r in caplog.records] == ["Saving the cache"]


def _straggled(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == STRAGGLER]


def test_a_thread_that_logs_on_after_its_job_holds_up_no_close_of_the_engine(
    caplog: pytest.LogCaptureFixture,
) -> None:
    host = EngineHost(f"engine_targets:{flood_after_the_job.__name__}", WAIT_S)
    job = host.start(REQUEST)
    try:
        events = events_until_finished(job)
        during_the_job = len(_straggled(caplog))
    finally:
        host.close()

    assert isinstance(events[-1], Done)
    assert job._engine.process.exitcode == 0
    assert len(_straggled(caplog)) > during_the_job


def test_closing_while_another_thread_follows_the_job_passes_every_record_whole(
    caplog: pytest.LogCaptureFixture,
) -> None:
    host = EngineHost(f"engine_targets:{flood_during_the_job.__name__}", IMPATIENT_S)
    job = host.start(REQUEST)
    followed: list[EngineEvent | None] = []

    def follow() -> None:
        while not job.finished:
            followed.append(job.poll(POLL_S))

    with threads_end():
        follower = threading.Thread(target=follow, name="follower")
        follower.start()
        wait_until(lambda: bool(_straggled(caplog)), what="a record from the engine")
        host.close()
        joined(follower)

    assert set(_straggled(caplog)) == {f"still busy {LONG}"}
    assert isinstance(followed[-1], Failed)


class _Sending:
    def __init__(self) -> None:
        self.closed = False

    def send(self, item: EngineEvent | Logged, /) -> None:
        del item
        if self.closed:
            msg = "handle is closed"
            raise OSError(msg)

    def close(self) -> None:
        self.closed = True


def test_a_record_logged_after_the_engine_closed_its_pipe_is_no_logging_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sending = _Sending()

    process._serve(f"engine_targets:{echo.__name__}", Ends(), sending)
    logging.getLogger(STRAGGLER).warning("Still saving the cache")

    assert sending.closed
    assert "--- Logging error ---" not in capsys.readouterr().err
