import json
import os
import sys
import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hang_guards import threads_end

from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes, Summary
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript, Utterance
from pyscribe.storage.atomic import write_text_atomic
from pyscribe.storage.runs import RunStore, RunStoreError
from pyscribe.storage.settings import Settings, SettingsError, SettingsStore

CREATED = datetime(2026, 11, 26, 9, 30, 0, tzinfo=UTC)


def _info(run_id: str, state: RecordingState = RecordingState.COMPLETE) -> RunInfo:
    track = TrackInfo(
        file="01-mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16_000
    )
    return RunInfo(id=run_id, created=CREATED, duration_s=3.0, state=state, tracks=(track,))


def test_atomic_write_replaces_content_and_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "a.json"
    write_text_atomic(target, "eins")
    write_text_atomic(target, "zwei ü 🎙")

    assert target.read_text(encoding="utf-8") == "zwei ü 🎙"
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_new_run_dirs_are_unique_per_second(tmp_path: Path) -> None:
    store = RunStore(tmp_path)

    first, _ = store.folders.create(CREATED)
    second, path = store.folders.create(CREATED)

    assert first == "2026-11-26_09-30-00"
    assert second == "2026-11-26_09-30-00-2"
    assert path.is_dir()


def test_info_status_and_transcript_round_trip(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)
    transcript = Transcript(
        utterances=(Utterance(start=1, end=2, speaker="Mic", text="Grüezi"),),
        model="m",
        language="de",
    )

    store.save_info(_info(run_id))
    store.save_status(run_id, JobStatus(state=JobState.DONE, progress=1.0))
    store.save_transcript(run_id, transcript)

    assert store.load_info(run_id) == _info(run_id)
    assert store.load_status(run_id) == JobStatus(state=JobState.DONE, progress=1.0)
    assert store.load_transcript(run_id) == transcript
    text = (tmp_path / run_id / "transcript.txt").read_text(encoding="utf-8")
    assert text == "[00:00:01] Mic: Grüezi\n"


def test_missing_status_and_transcript_are_none(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)

    assert store.load_status(run_id) is None
    assert store.load_transcript(run_id) is None


def test_list_runs_newest_first_and_reports_broken_metadata(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    old, _ = store.folders.create(CREATED)
    new, _ = store.folders.create(CREATED.replace(hour=10))
    store.save_info(_info(old))
    store.save_info(_info(new))
    broken = tmp_path / "2026-12-01_11-00-00"
    broken.mkdir()
    (broken / "recording.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "unrelated-folder").mkdir()

    runs = store.listing.runs()

    assert [r.id for r in runs] == ["2026-12-01_11-00-00", new, old]
    assert runs[0].info is None
    assert runs[0].problem is not None
    assert "recording.json" in runs[0].problem


def test_run_with_a_mangled_info_file_is_listed_with_its_problem(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    broken = tmp_path / "2026-11-26_11-00-00"
    broken.mkdir()
    (broken / "recording.json").write_bytes(b'{"id": "\xff\xfe"}')

    [run] = store.listing.runs()

    assert run.info is None
    assert run.problem is not None


def test_list_runs_of_missing_root_is_empty(tmp_path: Path) -> None:
    assert RunStore(tmp_path / "does-not-exist").listing.runs() == []


@pytest.mark.parametrize("bad", ["..", "../x", "a/b", "", "C:\\x"])
def test_run_ids_cannot_escape_the_root(tmp_path: Path, bad: str) -> None:
    with pytest.raises(RunStoreError, match="run id"):
        RunStore(tmp_path).folders.run_dir(bad)


def test_concurrent_status_writes_do_not_corrupt(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)

    def writer(stage: str) -> None:
        for i in range(50):
            store.save_status(
                run_id, JobStatus(state=JobState.RUNNING).with_progress(stage, i / 50)
            )
            assert store.load_status(run_id) is not None

    threads = [threading.Thread(target=writer, args=(f"s{n}",)) for n in range(4)]
    # 200 fsynced writes in a row: a disk busy with other writes, as in a push check, slows them
    with threads_end():
        for t in threads:
            t.start()

    status = store.load_status(run_id)
    assert status is not None
    assert status.state is JobState.RUNNING


def test_settings_default_when_missing_and_round_trip(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "cfg" / "settings.json")
    settings = store.load()
    assert settings == Settings()

    changed = settings.model_copy(update={"save_dir": tmp_path / "Aufnahmen ü"})
    store.save(changed)

    assert store.load() == changed


def test_invalid_settings_file_names_the_file_and_the_fix(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"version": 1, "save_dir": 5, "nope": True}), encoding="utf-8")

    with pytest.raises(SettingsError, match=r"(?s)settings\.json.*delete"):
        SettingsStore(path).load()


def test_settings_saved_in_another_encoding_name_the_file_and_the_fix(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes('{"save_dir": "D:\\\\Aufnahmen für Kurse"}'.encode("cp1252"))  # Notepad, ANSI

    with pytest.raises(SettingsError, match=r"(?s)settings\.json.*delete"):
        SettingsStore(path).load()


def _run_with_transcript(store: RunStore) -> str:
    run_id, path = store.folders.create(CREATED)
    store.save_info(_info(run_id))
    (path / "01-mic.flac").write_bytes(b"audio")
    utterance = Utterance(start=0, end=1, speaker="Speaker 1", text="Grüezi")
    store.save_transcript(run_id, Transcript(utterances=(utterance,), model="m", language="de"))
    return run_id


def test_deleting_the_audio_keeps_the_transcript(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run_with_transcript(store)

    info = store.audio.delete(run_id)

    assert info.audio_deleted
    assert store.load_info(run_id) == info
    assert sorted(p.name for p in store.folders.run_dir(run_id).iterdir()) == [
        "recording.json",
        "transcript.json",
        "transcript.txt",
    ]


def test_deleting_a_run_removes_its_folder(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run_with_transcript(store)

    store.folders.delete(run_id)

    assert store.listing.runs() == []
    assert not store.folders.run_dir(run_id).exists()


def test_notes_round_trip_and_default_to_empty(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run_with_transcript(store)
    assert store.load_notes(run_id) == RunNotes()

    notes = RunNotes(
        title="Plan für Q1",
        summary=Summary(markdown="## Summary\n\nÜbersicht.", model="haiku", created=CREATED),
    )
    store.save_notes(run_id, notes)

    assert store.load_notes(run_id) == notes
    [entry] = store.listing.runs()
    assert entry.notes == notes


def test_unreadable_notes_are_reported_and_the_run_still_listed(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run_with_transcript(store)
    (store.folders.run_dir(run_id) / "notes.json").write_text("{broken", encoding="utf-8")

    [entry] = store.listing.runs()

    assert entry.info == _info(run_id)
    assert entry.notes == RunNotes()
    assert entry.problem is not None
    assert "notes.json" in entry.problem


def test_audio_size_counts_the_track_files_that_exist(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run_with_transcript(store)

    assert store.audio.size(run_id) == 5
    store.audio.delete(run_id)
    assert store.audio.size(run_id) == 0
    assert store.load_notes(run_id) == RunNotes()


def test_a_failed_atomic_write_keeps_the_old_file_and_leaves_no_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.json"
    write_text_atomic(target, "alt")

    def refuse(self: Path, target: Path) -> Path:
        del self, target
        msg = "disk detached"
        raise OSError(msg)

    monkeypatch.setattr(Path, "replace", refuse)
    with pytest.raises(OSError, match="disk detached"):
        write_text_atomic(target, "neu")

    assert target.read_text(encoding="utf-8") == "alt"
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_run_folder_names_that_are_all_taken_report_that_no_folder_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path)
    created: list[Path] = []
    real_mkdir = Path.mkdir

    def taken(self: Path, *, parents: bool = False, exist_ok: bool = False) -> None:
        if parents:
            real_mkdir(self, parents=True, exist_ok=exist_ok)
            return
        created.append(self)
        raise FileExistsError(self)

    monkeypatch.setattr(Path, "mkdir", taken)

    with pytest.raises(
        RunStoreError, match=r"Could not create a run folder for 2026-11-26_09-30-00"
    ):
        store.folders.create(CREATED)

    assert [p.name for p in created[:3]] == [
        "2026-11-26_09-30-00",
        "2026-11-26_09-30-00-2",
        "2026-11-26_09-30-00-3",
    ]
    assert len(created) == 999


def test_one_run_is_read_by_its_id_and_is_none_once_gone(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)
    assert store.listing.entry(run_id) is None

    store.save_info(_info(run_id))
    entry = store.listing.entry(run_id)
    assert entry is not None
    assert entry.info == _info(run_id)

    store.folders.delete(run_id)
    assert store.listing.entry(run_id) is None
    assert store.listing.entry("../" + run_id) is None


def test_notes_are_stored_with_their_format_version(tmp_path: Path) -> None:
    """Later versions read the version first, to upgrade older notes in place."""
    store = RunStore(tmp_path)
    run_id, _ = store.folders.create(CREATED)
    store.save_info(_info(run_id))

    store.save_notes(run_id, RunNotes(title="Weekly sync"))

    stored = json.loads((store.folders.run_dir(run_id) / "notes.json").read_text(encoding="utf-8"))
    assert stored == {
        "version": 1,
        "title": "Weekly sync",
        "summary": None,
        "archived": False,
        "exports": [],
        "user_notes": "",
    }


@pytest.mark.parametrize("text", ["{not json", "[]", '{"version": 2}'])
def test_a_settings_file_that_is_not_settings_is_an_error_naming_the_file(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(SettingsError, match=r"Cannot read settings file .*settings\.json"):
        SettingsStore(path).load()


def test_runs_are_listed_by_when_they_began_not_by_their_folder_names(tmp_path: Path) -> None:
    """List a run made after the clock was turned back (daylight saving) above the earlier one.

    The later run has the earlier name; the same happens when the computer travels west.
    """
    store = RunStore(tmp_path)
    first, _ = store.folders.create(datetime(2026, 10, 25, 2, 30, tzinfo=UTC))
    second, _ = store.folders.create(datetime(2026, 10, 25, 2, 15, tzinfo=UTC))
    began_first = datetime(2026, 10, 25, 0, 30, tzinfo=UTC)
    began_second = datetime(2026, 10, 25, 1, 15, tzinfo=UTC)
    store.save_info(_info(first).model_copy(update={"created": began_first}))
    store.save_info(_info(second).model_copy(update={"created": began_second}))

    assert [r.id for r in store.listing.runs()] == [second, first]


def test_runs_that_began_in_the_same_second_are_listed_in_the_order_they_were_made(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)
    ids = [store.folders.create(CREATED)[0] for _ in range(3)]
    for run_id in ids:
        store.save_info(_info(run_id))

    assert [r.id for r in store.listing.runs()] == ids[::-1]


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        ("linux", ["open folder", "sync folder", "close folder"]),
        ("darwin", ["open folder", "sync folder", "close folder"]),
        ("win32", []),  # a folder cannot be opened there; the journal commits the rename
    ],
)
def test_a_written_file_is_made_durable_by_syncing_its_folder_where_that_is_possible(
    platform: str, expected: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    real_open, real_fsync, real_close = os.open, os.fsync, os.close
    folder_handle = 987_654

    def opened(path: str | Path, flags: int, *args: int, **kwargs: int) -> int:
        if Path(path) == tmp_path:
            calls.append("open folder")
            return folder_handle
        return real_open(path, flags, *args, **kwargs)

    def synced(handle: int) -> None:
        if handle == folder_handle:
            calls.append("sync folder")
        else:
            real_fsync(handle)

    def closed(handle: int) -> None:
        if handle == folder_handle:
            calls.append("close folder")
        else:
            real_close(handle)

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "open", opened)
    monkeypatch.setattr(os, "fsync", synced)
    monkeypatch.setattr(os, "close", closed)

    write_text_atomic(tmp_path / "status.json", "{}")

    assert calls == expected
    assert (tmp_path / "status.json").read_text(encoding="utf-8") == "{}"
