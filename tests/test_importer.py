import shutil
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
from av.stream import Disposition
from fake_services import SwitchStore

from pyscribe.audio.importer import MAX_EXTENSION, import_audio, recover_interrupted
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.runs import RunStore

NOW = datetime(2026, 11, 26, 8, tzinfo=UTC)
RATE = 16_000


def _crashed_run(store: RunStore, files: dict[str, bytes | None]) -> str:
    run_id, path = store.folders.create(NOW)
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
    assert (store.folders.run_dir(info.id) / track.file).read_bytes() == source.read_bytes()
    assert store.load_info(info.id) == info
    assert sorted(p.name for p in store.folders.run_dir(info.id).iterdir()) == [
        "01-audio.wav",
        "recording.json",
    ]


def _configured[T](thing: T, **attributes: object) -> T:
    for name, value in attributes.items():
        setattr(thing, name, value)
    return thing


def _picture(index: int, per_second: int) -> av.VideoFrame:
    frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")
    return _configured(frame, pts=index, time_base=Fraction(1, per_second))


def _sound(index: int) -> av.AudioFrame:
    frame = av.AudioFrame.from_ndarray(
        np.full((1, RATE // 10), 3000, np.int16), format="s16", layout="mono"
    )
    return _configured(
        frame, sample_rate=RATE, pts=index * (RATE // 10), time_base=Fraction(1, RATE)
    )


def _video_file(path: Path, *, picture_s: float, sound_s: float) -> Path:
    with av.open(str(path), "w") as out:
        video = _configured(
            out.add_stream("mpeg4", rate=10), width=64, height=64, pix_fmt="yuv420p"
        )
        audio = _configured(out.add_stream("pcm_s16le", rate=RATE), layout="mono")
        for i in range(round(picture_s * 10)):
            out.mux(video.encode(_picture(i, 10)))
        for i in range(round(sound_s * 10)):
            out.mux(audio.encode(_sound(i)))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))
    return path


def test_a_video_is_imported_as_its_sound_alone_with_the_duration_of_the_sound(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "runs")
    source = _video_file(tmp_path / "talk.mkv", picture_s=10, sound_s=2)

    info = import_audio(store, source, NOW)

    (track,) = info.tracks
    assert info.duration_s == pytest.approx(2.0, abs=0.05)
    assert (track.file, track.sample_rate) == ("01-audio.flac", RATE)
    stored = store.folders.run_dir(info.id) / track.file
    assert stored.stat().st_size < source.stat().st_size
    data, rate = sf.read(stored)
    assert rate == RATE
    assert len(data) / rate == pytest.approx(2.0, abs=0.05)
    assert sorted(p.name for p in store.folders.run_dir(info.id).iterdir()) == [
        "01-audio.flac",
        "recording.json",
    ]


def _song_with_cover(path: Path) -> Path:
    with av.open(str(path), "w") as out:
        audio = _configured(out.add_stream("mp3", rate=RATE), layout="mono")
        cover = _configured(
            out.add_stream("mjpeg", rate=1),
            width=64,
            height=64,
            pix_fmt="yuvj420p",
            disposition=Disposition.attached_pic.value,  # PyAV 14 takes only an int here
        )
        out.mux(cover.encode(_picture(0, 1)))
        for i in range(10):
            out.mux(audio.encode(_sound(i)))
        out.mux(cover.encode(None))
        out.mux(audio.encode(None))
    return path


def test_a_song_with_cover_art_is_still_copied_as_it_is(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _song_with_cover(tmp_path / "song.mp3")

    info = import_audio(store, source, NOW)

    (track,) = info.tracks
    assert track.file == "01-audio.mp3"
    assert (store.folders.run_dir(info.id) / track.file).read_bytes() == source.read_bytes()


def test_a_video_whose_audio_stream_holds_no_sound_is_refused(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _video_file(tmp_path / "silent.mkv", picture_s=2, sound_s=0)

    with pytest.raises(AudioDecodeError, match=r"silent\.mkv contains no audio\."):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []


def test_a_file_that_is_not_audio_at_all_is_refused_and_creates_no_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = tmp_path / "notes.mp3"
    source.write_text("these are not sound", encoding="utf-8")

    with pytest.raises(AudioDecodeError, match="Cannot read"):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []


def test_a_file_without_audio_is_refused_and_creates_no_run(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "empty.wav", 0)

    with pytest.raises(AudioDecodeError, match=r"empty\.wav contains no audio\."):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []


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

    assert store.listing.runs() == []
    assert list(store.folders.root.iterdir()) == []


@pytest.mark.parametrize(
    "crash", [OSError("disk full"), KeyboardInterrupt()], ids=["error", "interrupt"]
)
def test_an_import_that_fails_after_the_copy_leaves_no_run_folder_behind(
    tmp_path: Path, crash: BaseException
) -> None:
    store = SwitchStore(tmp_path / "runs")
    source = _audio_file(tmp_path / "talk.wav", 1.0)
    store.switches.save_info_error = crash
    with pytest.raises(type(crash)):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []
    assert list(store.folders.root.iterdir()) == []


def test_recovery_leaves_finished_and_unreadable_runs_alone(tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    imported = import_audio(store, _audio_file(tmp_path / "talk.wav", 1.0), NOW)
    _, broken_dir = store.folders.create(NOW.replace(hour=9))
    (broken_dir / "recording.json").write_text("{not json", encoding="utf-8")

    assert recover_interrupted(store) == []

    assert store.load_info(imported.id) == imported


@pytest.mark.parametrize(
    ("name", "file"),
    [
        ("talk.WAV ", "01-audio.wav"),
        ("talk", "01-audio"),
        ("talk." + "x" * 200, "01-audio." + "x" * MAX_EXTENSION),
    ],
)
def test_an_extension_some_system_cannot_store_is_cleaned_out_of_the_track_name(
    tmp_path: Path, name: str, file: str
) -> None:
    store = RunStore(tmp_path / "runs")
    source = tmp_path / name
    sf.write(source, np.zeros(RATE, dtype=np.float32), RATE, format="WAV")

    info = import_audio(store, source, NOW)

    (track,) = info.tracks
    assert track.file == file
    assert (store.folders.run_dir(info.id) / track.file).is_file()
    assert Manifest(options=TranscriptionOptions(), tracks=(track.file,)).tracks == (track.file,)
