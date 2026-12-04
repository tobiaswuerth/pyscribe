import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pyscribe.audio.importer import import_audio, recover_interrupted
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 8, tzinfo=UTC)
RATE = 16_000


def _crashed_run(store: RunStore, files: dict[str, bytes | None]) -> str:
    """Make a run that a crash left "recording"; a file given as None gets 1.5 s of FLAC audio."""
    run_id, path = store.create_run_dir(NOW)
    tracks = []
    for name, content in files.items():
        if content is None:
            sf.write(path / name, np.full(round(1.5 * RATE), 0.1, dtype=np.float32), RATE)
        else:
            (path / name).write_bytes(content)
        tracks.append(
            TrackInfo(
                file=name, label="Mic", kind=TrackKind.INPUT, device_name="Mic", sample_rate=RATE
            )
        )
    store.save_info(
        RunInfo(
            id=run_id, created=NOW, duration_s=0, state=RecordingState.RECORDING, tracks=(*tracks,)
        )
    )
    return run_id


def test_crashed_recording_is_marked_interrupted_with_the_audio_it_kept(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    run_id = _crashed_run(store, {"01-mic.flac": None})

    assert recover_interrupted(store) == [run_id]

    info = store.load_info(run_id)
    assert info.state is RecordingState.INTERRUPTED
    assert info.duration_s == pytest.approx(1.5, abs=0.05)


def test_an_unreadable_track_does_not_stop_the_recovery(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    cut_in_header = b"fLaC\x00\x00\x00\x22"  # the app was killed right after starting to record
    broken = _crashed_run(store, {"01-mic.flac": cut_in_header, "02-mic.flac": None})
    garbage_only = _crashed_run(store, {"01-mic.flac": cut_in_header})

    assert sorted(recover_interrupted(store)) == sorted([broken, garbage_only])

    assert store.load_info(broken).duration_s == pytest.approx(1.5, abs=0.05)
    assert store.load_info(garbage_only).state is RecordingState.INTERRUPTED
    assert store.load_info(garbage_only).duration_s == 0


def _audio_file(path: Path, seconds: float) -> Path:
    sf.write(path, np.full(round(seconds * RATE), 0.1, dtype=np.float32), RATE)
    return path


def test_an_imported_file_becomes_a_complete_run_with_a_copy_of_the_audio(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "Talk.WAV", 1.5)

    info = import_audio(store, source, NOW)

    assert info.state is RecordingState.COMPLETE
    assert info.source == "import"
    assert info.duration_s == pytest.approx(1.5, abs=0.05)
    (track,) = info.tracks
    assert (track.file, track.kind, track.device_name, track.sample_rate) == (
        "01-audio.wav",
        TrackKind.FILE,
        "Talk.WAV",
        RATE,
    )
    assert (store.run_dir(info.id) / track.file).read_bytes() == source.read_bytes()
    assert store.load_info(info.id) == info
    assert sorted(p.name for p in store.run_dir(info.id).iterdir()) == [
        "01-audio.wav",
        "recording.json",
    ]


def test_a_file_without_audio_is_refused_and_creates_no_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "empty.wav", 0)

    with pytest.raises(AudioDecodeError, match=r"empty\.wav contains no audio\."):
        import_audio(store, source, NOW)

    assert store.list_runs() == []


def test_a_failed_copy_removes_the_half_made_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RunStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "talk.wav", 1.0)

    def refuse(src: Path, dst: Path) -> None:
        del src, dst
        msg = "disk full"
        raise OSError(msg)

    monkeypatch.setattr(shutil, "copyfile", refuse)
    with pytest.raises(OSError, match="disk full"):
        import_audio(store, source, NOW)

    assert store.list_runs() == []
    assert list(store.root.iterdir()) == []


@pytest.mark.parametrize(
    "crash", [OSError("disk full"), KeyboardInterrupt()], ids=["error", "interrupt"]
)
def test_an_import_that_fails_after_the_copy_leaves_no_run_folder_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, crash: BaseException
) -> None:
    store = RunStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "talk.wav", 1.0)

    def refuse(info: RunInfo) -> None:
        del info
        raise crash

    monkeypatch.setattr(store, "save_info", refuse)
    with pytest.raises(type(crash)):
        import_audio(store, source, NOW)

    assert store.list_runs() == []
    assert list(store.root.iterdir()) == []  # neither the copy nor a .partial file is left


def test_recovery_leaves_finished_and_unreadable_runs_alone(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    imported = import_audio(store, _audio_file(tmp_path / "talk.wav", 1.0), NOW)
    _, broken_dir = store.create_run_dir(NOW.replace(hour=9))
    (broken_dir / "recording.json").write_text("{not json", encoding="utf-8")

    assert recover_interrupted(store) == []

    assert store.load_info(imported.id) == imported
