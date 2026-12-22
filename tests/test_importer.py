import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal, override

import av
import numpy as np
import pytest
import soundfile as sf
from av.stream import Disposition, Stream
from fake_services import SwitchStore

from pyscribe.audio.importer import MAX_EXTENSION, import_audio, recover_interrupted
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.domain.transcription import TranscriptionOptions
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.jobs.protocol import Manifest
from pyscribe.storage.runs import RunStore, RunStoreError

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


class _HoldsOne(RunStore):
    def __init__(self, root: Path, error: Exception) -> None:
        super().__init__(root)
        self.held = ""
        self._error = error

    @override
    def save_info(self, info: RunInfo) -> None:
        if info.id == self.held:
            raise self._error
        super().save_info(info)


@pytest.mark.parametrize(
    "error",
    [PermissionError("recording.json is read-only"), RunStoreError("its folder is gone")],
    ids=["read-only", "gone"],
)
def test_a_recording_that_cannot_be_marked_stops_neither_the_start_nor_the_other_recoveries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    store = _HoldsOne(tmp_path, error)
    crashed = [_crashed_run(store, {"01-mic.flac": None}) for _ in range(3)]
    store.held = held = sorted(crashed)[1]

    recovered = recover_interrupted(store)

    assert sorted([*recovered, held]) == sorted(crashed)
    assert held not in recovered
    assert store.load_info(held).state is RecordingState.RECORDING
    assert f"Could not mark recording {held} as interrupted: {error}" in caplog.text
    store.held = ""
    assert recover_interrupted(store) == [held]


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


def _coded[S: Stream](stream: S, **attributes: object) -> S:
    _configured(stream.codec_context, **attributes)
    return stream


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


def _sound_of_no_number(_index: int) -> av.AudioFrame:
    samples = np.full((1, RATE), 0.25, np.float32)
    samples[0, :3] = [np.nan, np.inf, -np.inf]
    frame = av.AudioFrame.from_ndarray(samples, format="flt", layout="mono")
    return _configured(frame, sample_rate=RATE, pts=0, time_base=Fraction(1, RATE))


def _video_file(
    path: Path,
    *,
    picture_s: float,
    sounds: int,
    codec: Literal["pcm_s16le", "pcm_f32le"] = "pcm_s16le",
    sound: Callable[[int], av.AudioFrame] = _sound,
) -> Path:
    with av.open(str(path), "w") as out:
        video = _coded(out.add_stream("mpeg4", rate=10), width=64, height=64, pix_fmt="yuv420p")
        audio = _coded(out.add_stream(codec, rate=RATE), layout="mono")
        for i in range(round(picture_s * 10)):
            out.mux(video.encode(_picture(i, 10)))
        for i in range(sounds):
            out.mux(audio.encode(sound(i)))
        out.mux(video.encode(None))
        out.mux(audio.encode(None))
    return path


def test_a_video_is_imported_as_its_sound_alone_with_the_duration_of_the_sound(
    tmp_path: Path,
) -> None:
    store = RunStore(tmp_path / "runs")
    source = _video_file(tmp_path / "talk.mkv", picture_s=10, sounds=20)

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


def test_samples_of_a_video_that_are_no_number_spoil_only_themselves(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "runs")
    source = _video_file(
        tmp_path / "talk.mkv",
        picture_s=1,
        sounds=1,
        codec="pcm_f32le",
        sound=_sound_of_no_number,
    )

    info = import_audio(store, source, NOW)

    data, _ = sf.read(store.folders.run_dir(info.id) / info.tracks[0].file)
    assert data[:4] == pytest.approx([0.0, 1.0, -1.0, 0.25], abs=0.001)


def _song_with_cover(path: Path) -> Path:
    with av.open(str(path), "w") as out:
        audio = _coded(out.add_stream("mp3", rate=RATE), layout="mono")
        cover = _configured(
            _coded(out.add_stream("mjpeg", rate=1), width=64, height=64, pix_fmt="yuvj420p"),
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
    source = _video_file(tmp_path / "silent.mkv", picture_s=2, sounds=0)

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


def test_a_file_with_more_channels_than_can_be_mixed_is_refused_and_creates_no_run(
    tmp_path: Path,
) -> None:
    source = tmp_path / "field.wav"
    sf.write(source, np.zeros((RATE, 9), dtype=np.float32), RATE)
    store = RunStore(tmp_path / "runs")

    with pytest.raises(AudioDecodeError, match=r"Cannot decode .*field\.wav"):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []


def test_a_file_whose_audio_is_all_damaged_is_refused_and_creates_no_run(tmp_path: Path) -> None:
    source = tmp_path / "damaged.flac"
    sf.write(source, np.zeros(RATE, dtype=np.float32), RATE, format="FLAC")
    header = source.read_bytes()[:86]
    source.write_bytes(header + bytes(500))
    store = RunStore(tmp_path / "runs")

    with pytest.raises(AudioDecodeError, match=r"damaged\.flac"):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []


def test_a_file_of_an_unknown_codec_is_refused_and_creates_no_run(tmp_path: Path) -> None:
    source = tmp_path / "strange.wav"
    sf.write(source, np.zeros(RATE, dtype=np.float32), RATE)
    data = bytearray(source.read_bytes())
    data[20:22] = b"\x34\x12"  # the WAV header's format tag
    source.write_bytes(data)
    store = RunStore(tmp_path / "runs")

    with pytest.raises(AudioDecodeError, match=r"strange\.wav .*format"):
        import_audio(store, source, NOW)

    assert store.listing.runs() == []
