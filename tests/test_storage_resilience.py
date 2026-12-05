"""Storage when files are held by other programs, writes were killed, or a newer PyScribe wrote."""

import json
import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from pyscribe.domain.jobs import JobState
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.storage import atomic
from pyscribe.storage.atomic import write_text_atomic
from pyscribe.storage.runs import RunStore, RunStoreError
from pyscribe.storage.settings import SettingsStore

CREATED = datetime(2026, 11, 26, 9, 30, 0, tzinfo=UTC)
LOCKED = "The process cannot access the file because it is being used by another process"
STALE_TEMP = ".recording.json.ab12cd34.tmp"
FRESH_TEMP = ".transcription.json.ef56gh78.tmp"


def _run(store: RunStore) -> str:
    run_id, path = store.create_run_dir(CREATED)
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16_000
    )
    store.save_info(
        RunInfo(
            id=run_id,
            created=CREATED,
            duration_s=3.0,
            state=RecordingState.COMPLETE,
            tracks=(track,),
        )
    )
    (path / "01-mic.flac").write_bytes(b"audio")
    return run_id


def _age(path: Path, seconds: float) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


def _refuse_for(monkeypatch: pytest.MonkeyPatch, method: str, name: str) -> list[Path]:
    """Make Path.<method> raise PermissionError for paths called `name`; return the refused ones."""
    refused: list[Path] = []
    real = getattr(Path, method)

    def guarded(self: Path, *args: object, **kwargs: object) -> object:
        if self.name == name:
            refused.append(self)
            raise PermissionError(LOCKED)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, method, guarded)
    return refused


# Replacing a file another process is reading (a virus scanner, a player) ------------------------


def test_a_file_that_is_briefly_held_by_another_program_is_replaced_once_it_is_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic, "REPLACE_DELAY_S", 0.0)
    target = tmp_path / "transcription.json"
    write_text_atomic(target, "old")
    real_replace = Path.replace
    refusals = [PermissionError(LOCKED)] * 3

    def replace(self: Path, destination: Path) -> Path:
        if refusals:
            raise refusals.pop()
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", replace)

    write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "new"
    assert refusals == []
    assert [p.name for p in tmp_path.iterdir()] == ["transcription.json"]


def test_a_file_that_stays_held_keeps_its_old_content_and_the_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic, "REPLACE_DELAY_S", 0.0)
    target = tmp_path / "transcription.json"
    write_text_atomic(target, "old")
    attempts: list[Path] = []

    def replace(self: Path, destination: Path) -> Path:
        del destination
        attempts.append(self)
        raise PermissionError(LOCKED)

    monkeypatch.setattr(Path, "replace", replace)

    with pytest.raises(PermissionError, match="another process"):
        write_text_atomic(target, "new")

    assert len(attempts) == atomic.REPLACE_ATTEMPTS
    assert target.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["transcription.json"]


# Temp files of writes that were killed ----------------------------------------------------------


def test_old_temp_files_of_killed_writes_are_swept_when_runs_are_listed(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    folder = store.run_dir(_run(store))
    (folder / STALE_TEMP).write_text("{", encoding="utf-8")
    (folder / FRESH_TEMP).write_text("{", encoding="utf-8")
    (folder / ".keep.tmp").write_text("not ours", encoding="utf-8")
    _age(folder / STALE_TEMP, 2 * 3600)

    RunStore(tmp_path).list_runs()  # a new process listing the runs

    assert sorted(p.name for p in folder.iterdir() if p.name.startswith(".")) == [
        ".keep.tmp",
        FRESH_TEMP,
    ]


def test_old_temp_files_are_swept_when_a_run_is_written(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    folder = store.run_dir(run_id)
    (folder / STALE_TEMP).write_text("{", encoding="utf-8")
    _age(folder / STALE_TEMP, 2 * 3600)

    RunStore(tmp_path).save_notes(run_id, store.load_notes(run_id))

    assert not (folder / STALE_TEMP).exists()


def test_a_temp_file_that_cannot_be_removed_is_logged_and_does_not_stop_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    stuck = store.run_dir(run_id) / STALE_TEMP
    stuck.write_text("{", encoding="utf-8")
    _age(stuck, 2 * 3600)
    _refuse_for(monkeypatch, "unlink", STALE_TEMP)

    with caplog.at_level(logging.WARNING):
        entries = RunStore(tmp_path).list_runs()

    assert [e.id for e in entries] == [run_id]
    assert f"Cannot remove the stale temp file {stuck}" in caplog.text


# Deleting a run: all or nothing -----------------------------------------------------------------


def test_a_run_with_a_file_in_use_is_not_half_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    folder = store.run_dir(run_id)
    refused = _refuse_for(monkeypatch, "rename", run_id)  # Windows: a player holds a track open

    with pytest.raises(RunStoreError) as raised:
        store.delete_run(run_id)

    assert refused == [folder]
    assert str(folder) in str(raised.value)
    assert "another process" in str(raised.value)
    assert "Close whatever uses" in str(raised.value)
    assert (folder / "01-mic.flac").read_bytes() == b"audio"
    assert [e.id for e in store.list_runs()] == [run_id]
    assert store.load_info(run_id).tracks[0].file == "01-mic.flac"


def test_deleting_a_run_leaves_no_trace_and_the_id_can_be_reused(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)

    store.delete_run(run_id)

    assert list(tmp_path.iterdir()) == []
    assert _run(store) == run_id


def test_a_deleted_run_whose_files_cannot_all_be_removed_is_gone_for_the_user_and_swept_later(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    other = _run(store)  # created in the same second: "<id>-2"
    real_unlink = os.unlink

    def unlink(path: str, *, dir_fd: int | None = None) -> None:
        if Path(path).name == "01-mic.flac":  # rmtree removes files with os.unlink
            raise PermissionError(LOCKED)
        real_unlink(path, dir_fd=dir_fd)

    with monkeypatch.context() as stuck, caplog.at_level(logging.WARNING):
        stuck.setattr(os, "unlink", unlink)
        store.delete_run(run_id)

    assert not store.run_dir(run_id).exists()
    assert "Could not remove" in caplog.text
    assert "01-mic.flac" in caplog.text
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".")]
    assert len(leftovers) == 1

    assert [e.id for e in RunStore(tmp_path).list_runs()] == [other]  # PyScribe starts again

    assert [p.name for p in tmp_path.iterdir()] == [other]


# Files written by a newer 2.x version ---------------------------------------------------------


def _save_status_text(store: RunStore, run_id: str, **fields: object) -> None:
    text = json.dumps({"stage": "Transcribing", "model": "german-turbo", **fields})
    (store.run_dir(run_id) / "transcription.json").write_text(text, encoding="utf-8")


def test_a_run_with_a_job_state_of_a_newer_version_is_shown_as_such(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    _save_status_text(store, run_id, state="paused", future_field=1)

    status = store.load_status(run_id)

    assert status is not None
    assert status.state is JobState.FAILED
    assert status.model == "german-turbo"
    assert status.error is not None
    assert "'paused'" in status.error
    assert "newer PyScribe" in status.error
    assert "transcribe again" in status.error.lower()


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        json.dumps({"state": "done", "progress": "far"}),
        json.dumps({"state": ["done"]}),
    ],
    ids=["not json", "a bad value besides the state", "a state of another type"],
)
def test_a_status_file_that_is_really_damaged_is_still_an_error(tmp_path: Path, text: str) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    (store.run_dir(run_id) / "transcription.json").write_text(text, encoding="utf-8")

    with pytest.raises(ValidationError):
        store.load_status(run_id)


def _settings_path(tmp_path: Path, **fields: object) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"version": 1, **fields}), encoding="utf-8")
    return path


def test_a_model_of_a_newer_version_falls_back_to_the_default_and_keeps_the_rest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _settings_path(
        tmp_path,
        selected_devices=["mic-1"],
        transcription={
            "options": {"model": "swiss-german-v2", "device": "cpu", "diarize": False},
            "remote_url": "http://worker.example:41738",
        },
    )

    with caplog.at_level(logging.WARNING):
        settings = SettingsStore(path).load()

    assert settings.transcription.options.model == "german-turbo"
    assert settings.transcription.options.device == "cpu"
    assert not settings.transcription.options.diarize
    assert settings.transcription.remote_url == "http://worker.example:41738"
    assert settings.selected_devices == ("mic-1",)
    assert "transcription.options.model" in caplog.text
    assert "swiss-german-v2" in caplog.text
    assert str(path) in caplog.text


def test_a_language_of_a_newer_version_falls_back_to_the_default(tmp_path: Path) -> None:
    path = _settings_path(tmp_path, transcription={"options": {"language": "fr", "device": "cpu"}})

    settings = SettingsStore(path).load()

    assert settings.transcription.options.language == "de"
    assert settings.transcription.options.device == "cpu"


def test_a_model_and_language_that_only_fit_a_newer_version_reset_the_options(
    tmp_path: Path,
) -> None:
    path = _settings_path(
        tmp_path,
        transcription={
            "options": {"model": "french-turbo", "language": "en"},
            "remote_url": "http://worker.example",
        },
    )

    settings = SettingsStore(path).load()

    assert settings.transcription.options.model == "german-turbo"
    assert settings.transcription.options.language == "de"
    assert settings.transcription.remote_url == "http://worker.example"


def test_a_summary_model_of_a_newer_version_falls_back_to_the_default(tmp_path: Path) -> None:
    path = _settings_path(tmp_path, summary_model="opus-9", selected_devices=["mic-1"])

    settings = SettingsStore(path).load()

    assert settings.summary_model == "haiku"
    assert settings.selected_devices == ("mic-1",)
