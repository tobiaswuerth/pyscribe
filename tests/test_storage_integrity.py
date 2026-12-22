import json
import os
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hang_guards import WAIT_S

from pyscribe.audio.importer import recover_interrupted
from pyscribe.domain.cuts import Cut
from pyscribe.domain.file_names import TRANSCRIPT_JSON, TRANSCRIPT_TXT
from pyscribe.domain.jobs import JobState, JobStatus
from pyscribe.domain.notes import RunNotes, format_created
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcript import Transcript
from pyscribe.storage.runs import RunEntry, RunStore, RunStoreError
from pyscribe.storage.settings import Settings, SettingsStore

CREATED = datetime(2026, 11, 26, 9, 30, 0, tzinfo=UTC)
BOM = b"\xef\xbb\xbf"


def _track(file: str) -> TrackInfo:
    return TrackInfo(
        file=file, label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=16_000
    )


def _info(run_id: str, state: RecordingState = RecordingState.COMPLETE) -> RunInfo:
    return RunInfo(
        id=run_id,
        created=CREATED,
        duration_s=3.0,
        state=state,
        tracks=(_track("01-mic.flac"), _track("02-sys.flac")),
    )


def _run(store: RunStore, created: datetime = CREATED) -> str:
    run_id, path = store.folders.create(created)
    store.save_info(_info(run_id))
    (path / "01-mic.flac").write_bytes(b"a")
    (path / "02-sys.flac").write_bytes(b"b")
    return run_id


def test_a_copied_run_folder_is_its_own_run_and_deleting_its_audio_leaves_the_original(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)
    original = _run(store)
    copy = "2026-11-27_10-00-00"
    shutil.copytree(store.folders.run_dir(original), store.folders.run_dir(copy))

    assert store.load_info(copy).id == copy
    store.audio.delete(copy)

    assert store.load_info(copy).audio_deleted
    assert not store.load_info(original).audio_deleted
    assert [e.id for e in store.listing.runs()] == [copy, original]
    assert [e.info.id for e in store.listing.runs() if e.info] == [copy, original]


def test_recovering_a_copied_interrupted_run_marks_the_copy_only(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    original, path = store.folders.create(CREATED)
    store.save_info(_info(original, RecordingState.RECORDING))
    copy = "2026-11-27_10-00-00"
    shutil.copytree(path, store.folders.run_dir(copy))
    (store.folders.run_dir(copy) / "recording.json").write_bytes(
        (path / "recording.json").read_bytes().replace(original.encode(), b"other")
    )

    assert sorted(recover_interrupted(store)) == [original, copy]

    assert store.load_info(copy).state is RecordingState.INTERRUPTED
    assert store.load_info(original).state is RecordingState.INTERRUPTED
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("write", ["info", "status", "transcript", "notes"])
def test_writing_to_a_deleted_run_fails_and_does_not_recreate_the_folder(
    tmp_path: Path, write: str
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    info = store.load_info(run_id)
    store.folders.delete(run_id)

    writes = {
        "info": lambda: store.save_info(info),
        "status": lambda: store.save_status(run_id, JobStatus(state=JobState.DONE, progress=1.0)),
        "transcript": lambda: store.save_transcript(
            run_id, Transcript(utterances=(), model="m", language="de")
        ),
        "notes": lambda: store.save_notes(run_id, RunNotes(title="Late")),
    }
    with pytest.raises(RunStoreError, match=rf"{run_id}.*no longer exists"):
        writes[write]()

    assert not store.folders.run_dir(run_id).exists()


def test_files_with_a_utf8_bom_are_read(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    store.save_notes(run_id, RunNotes(title="Plan"))
    for name in ("recording.json", "notes.json"):
        file = store.folders.run_dir(run_id) / name
        file.write_bytes(BOM + file.read_bytes())

    [entry] = store.listing.runs()

    assert entry.problem is None
    assert entry.info == _info(run_id)
    assert entry.notes.title == "Plan"


def test_status_and_transcript_with_a_bom_are_read(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    store.save_status(run_id, JobStatus(state=JobState.DONE, progress=1.0))
    transcript = Transcript(utterances=(), model="m", language="de")
    store.save_transcript(run_id, transcript)
    for name in ("transcription.json", "transcript.json"):
        file = store.folders.run_dir(run_id) / name
        file.write_bytes(BOM + file.read_bytes())

    assert store.load_status(run_id) == JobStatus(state=JobState.DONE, progress=1.0)
    assert store.load_transcript(run_id) == transcript


def test_settings_with_a_utf8_bom_are_read_and_saved_without_one(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(BOM + b'{"version": 1, "summary_model": "haiku"}')

    settings = SettingsStore(path).load()
    SettingsStore(path).save(settings)

    assert settings == Settings(summary_model="haiku", save_dir=settings.save_dir)
    assert not path.read_bytes().startswith(BOM)


def _refuse_second_track(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    blocked = [True]
    real_unlink = Path.unlink

    def unlink(self: Path, *, missing_ok: bool = False) -> None:
        if self.name == "02-sys.flac" and blocked[0]:
            msg = "read-only"
            raise PermissionError(msg)
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    return blocked


def test_a_failed_audio_delete_names_the_file_and_a_retry_finishes_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    blocked = _refuse_second_track(monkeypatch)

    with pytest.raises(RunStoreError, match=r"(?s)02-sys\.flac.*Close whatever.*again"):
        store.audio.delete(run_id)
    assert not store.load_info(run_id).audio_deleted

    blocked[0] = False
    info = store.audio.delete(run_id)

    assert info.audio_deleted
    assert store.audio.size(run_id) == 0


def test_runs_created_in_the_same_second_sort_by_their_number(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    ids = [_run(store) for _ in range(12)]
    later = _run(store, CREATED + timedelta(seconds=1))
    earlier = _run(store, CREATED - timedelta(seconds=1))

    listed = [e.id for e in store.listing.runs()]

    assert listed == [later, *reversed(ids), earlier]
    assert listed[1] == "2026-11-26_09-30-00-12"


@pytest.mark.parametrize("name", ["2026-02-30_10-00-00", "1000-01-01_00-00-00"])
def test_an_unreadable_run_whose_name_no_clock_gave_is_listed_last(
    tmp_path: Path, name: str
) -> None:
    store = RunStore(tmp_path)
    readable = _run(store)
    (tmp_path / name).mkdir()
    (tmp_path / name / "recording.json").write_text("{broken", encoding="utf-8")

    entries = store.listing.runs()

    assert [entry.id for entry in entries] == [readable, name]
    assert entries[1].problem is not None


def _dated(tmp_path: Path, created: str) -> RunEntry:
    store = RunStore(tmp_path)
    run_id, path = store.folders.create(CREATED)
    info = _info(run_id).model_dump(mode="json") | {"created": created}
    (path / "recording.json").write_text(json.dumps(info), encoding="utf-8")
    [entry] = store.listing.runs()
    return entry


@pytest.mark.parametrize(
    "created",
    [
        "9999-12-31T23:59:59-05:00",
        "3000-01-01T00:00:00Z",
        "1969-12-31T23:59:59Z",
        "1970-01-01T00:59:59+01:00",
        "0001-01-01T00:00:00+05:00",
        "0001-01-01T00:00:00",
    ],
)
def test_a_start_that_not_every_system_can_show_marks_the_recording_damaged(
    tmp_path: Path, created: str
) -> None:
    entry = _dated(tmp_path, created)

    assert entry.info is None
    assert entry.problem is not None
    assert "A date lies between the years 1970 and 3000." in entry.problem


@pytest.mark.parametrize("created", ["1970-01-01T00:00:00Z", "2999-12-31T23:59:59Z"])
def test_the_first_and_the_last_start_that_can_be_shown_are_read(
    tmp_path: Path, created: str
) -> None:
    entry = _dated(tmp_path, created)

    assert entry.info is not None
    assert entry.info.created == datetime.fromisoformat(created)
    assert format_created(entry.info.created)


def test_a_start_without_a_time_zone_is_taken_as_the_time_here(tmp_path: Path) -> None:
    entry = _dated(tmp_path, "2026-11-26T09:30:00")

    assert entry.info is not None
    assert entry.info.created == datetime.fromisoformat("2026-11-26T09:30:00").astimezone()
    assert entry.info.created.tzinfo is not None
    five_hours_ahead = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from pathlib import Path; from pyscribe.storage.runs import RunStore; "
                "[entry] = RunStore(Path()).listing.runs(); print(entry.info.created.isoformat())"
            ),
        ],
        cwd=tmp_path,
        env=os.environ | {"TZ": "XST-5"},
        capture_output=True,
        text=True,
        timeout=WAIT_S,
        check=True,
    )
    assert five_hours_ahead.stdout.strip() == "2026-11-26T09:30:00+05:00"


def test_a_transcript_that_could_not_be_saved_completely_leaves_the_previous_one_in_place(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path)
    created = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
    run_id, path = store.folders.create(created)
    store.save_info(
        RunInfo(id=run_id, created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=())
    )
    before = Transcript(utterances=(), model="tiny", language="de")
    store.save_transcript(run_id, before)
    (path / TRANSCRIPT_TXT).unlink()
    (path / TRANSCRIPT_TXT).mkdir()  # in the way of the text, which is written first

    with pytest.raises((OSError, RunStoreError)):
        store.save_transcript(run_id, before.model_copy(update={"model": "large"}))

    assert store.load_transcript(run_id) == before


def test_a_track_whose_file_is_a_folder_is_not_audio(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id, path = store.folders.create(datetime(2026, 11, 26, 9, 30, tzinfo=UTC))
    tracks = tuple(
        TrackInfo(file=name, label="Mic", kind=TrackKind.INPUT, device_name="x", sample_rate=1)
        for name in ("01-mic.flac", "02-mic.flac")
    )
    info = RunInfo(
        id=run_id,
        created=datetime(2026, 11, 26, 9, 30, tzinfo=UTC),
        duration_s=1.0,
        state=RecordingState.COMPLETE,
        tracks=tracks,
    )
    store.save_info(info)
    (path / "01-mic.flac").write_bytes(b"audio")
    (path / "02-mic.flac").mkdir()

    assert store.audio.paths(run_id) == [path / "01-mic.flac"]


def test_cuts_that_cannot_be_written_with_their_transcript_change_nothing(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    created = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
    run_id, path = store.folders.create(created)
    info = RunInfo(
        id=run_id, created=created, duration_s=10, state=RecordingState.COMPLETE, tracks=()
    )
    store.save_info(info)
    (path / TRANSCRIPT_JSON).write_text("{damaged", encoding="utf-8")

    with pytest.raises(ValueError, match="Transcript"):
        store.cuts.change(run_id, lambda _info: (Cut(start_s=1.0, end_s=2.0),))

    assert store.load_info(run_id) == info


@pytest.mark.parametrize("length", ["NaN", "Infinity", "-Infinity", "-1"])
def test_a_stored_length_that_is_no_time_marks_the_recording_damaged(
    tmp_path: Path, length: str
) -> None:
    store = RunStore(tmp_path)
    run_id = _run(store)
    file = store.folders.run_dir(run_id) / "recording.json"
    text = file.read_text(encoding="utf-8")
    file.write_text(re.sub(r'"duration_s":\s*[0-9.]+', f'"duration_s": {length}', text), "utf-8")

    [entry] = store.listing.runs()

    assert entry.problem is not None
    assert "A recording's length is a number of seconds from 0." in entry.problem
