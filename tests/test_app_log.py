import logging
import re
import warnings
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path

import platformdirs
import pytest
from app_harness import log_into

from pyscribe import app as app_module


@pytest.fixture(autouse=True)
def _log_into_tmp_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with log_into(tmp_path, monkeypatch):
        yield


def _file_handlers() -> list[logging.Handler]:
    return [h for h in logging.getLogger().handlers if h.get_name() == app_module.LOG_HANDLER]


def test_the_messages_are_also_written_to_a_log_file_in_the_log_folder(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "pyscribe.log"

    app_module.configure_logging(log_file)
    logging.getLogger("pyscribe.test").warning("Something went wrong for Anna")

    assert "WARNING pyscribe.test: Something went wrong for Anna" in log_file.read_text("utf-8")


def test_a_message_about_a_name_no_codec_reads_is_written_with_its_bytes_shown(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "pyscribe.log"
    app_module.configure_logging(log_file)
    [handler] = _file_handlers()

    handler.handle(logging.makeLogRecord({"msg": "Cannot open M\udcfcller.wav"}))

    assert r"Cannot open M\udcfcller.wav" in log_file.read_text("utf-8")


def test_a_library_warning_is_written_with_its_time_process_and_place(tmp_path: Path) -> None:
    log_file = tmp_path / "pyscribe.log"

    app_module.configure_logging(log_file)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("Mean of empty slice", RuntimeWarning, stacklevel=1)

    assert re.search(
        r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} MainProcess WARNING py\.warnings: "
        r"\S*test_app_log\.py:\d+: RuntimeWarning: Mean of empty slice$",
        log_file.read_text("utf-8"),
        re.MULTILINE,
    )


def test_the_log_file_has_a_size_limit() -> None:
    app_module.configure_logging(app_module.default_log_path())

    [handler] = _file_handlers()
    assert isinstance(handler, RotatingFileHandler)
    assert (handler.maxBytes, handler.backupCount) == (1_000_000, 3)


def test_the_log_file_lies_in_the_platform_log_folder_of_pyscribe_without_an_author(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def log_folder(appname: str, *, appauthor: bool) -> Path:
        return tmp_path / appname / f"author-{appauthor}"

    monkeypatch.setattr(platformdirs, "user_log_path", log_folder)

    path = app_module.default_log_path()

    assert path == tmp_path / "PyScribe" / "author-False" / "pyscribe.log"


def test_configuring_the_log_twice_does_not_write_every_line_twice(tmp_path: Path) -> None:
    log_file = tmp_path / "pyscribe.log"

    app_module.configure_logging(log_file)
    app_module.configure_logging(log_file)
    logging.getLogger("pyscribe.test").warning("Once")

    assert log_file.read_text("utf-8").count("Once") == 1


def test_a_log_folder_that_cannot_be_created_does_not_stop_the_app(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger=app_module.__name__):
        app_module.configure_logging(blocker / "pyscribe.log")

    assert "Messages are not written to" in caplog.text
    assert _file_handlers() == []


def test_the_chatter_of_worker_polling_stays_out_of_the_log(tmp_path: Path) -> None:
    log_file = tmp_path / "pyscribe.log"

    logging.getLogger().setLevel(logging.INFO)  # as in the app: pytest's handlers stop basicConfig

    app_module.configure_logging(log_file)
    logging.getLogger("httpx2").info("GET http://worker.example/v1/jobs/run-1 200 OK")
    logging.getLogger("httpx2").warning("the worker closed the connection")
    logging.getLogger("pyscribe.test").info("Transcribing run-1")

    logged = log_file.read_text("utf-8")
    assert "GET http://worker.example" not in logged
    assert "WARNING httpx2: the worker closed the connection" in logged
    assert "INFO pyscribe.test: Transcribing run-1" in logged
