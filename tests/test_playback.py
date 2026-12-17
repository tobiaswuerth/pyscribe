import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from engine_pipeline_helpers import cut_flac
from hang_guards import WAIT_S, joined, threads_end, wait_released, wait_until
from starlette.requests import Request

from pyscribe.audio.peaks import ENVELOPE_PER_SECOND, view_columns
from pyscribe.audio.playback import playback_envelope, playback_mp3, playback_waveform
from pyscribe.domain.runs import RecordingState, RunInfo, TrackInfo, TrackKind
from pyscribe.engine.audio_io import SAMPLE_RATE, AudioDecodeError, decode_mono_16k, read_mixed
from pyscribe.storage.runs import AudioFiles, RunStore, RunStoreError
from pyscribe.ui.control.playback import Playback
from pyscribe.ui.playback import MP3, Reply, audio_reply, playback_reply
from pyscribe.ui.security import endpoint

RUN_ID = "2026-11-26_09-30-00"


def _tone(path: Path, seconds: float, rate: int = 48_000) -> None:
    t = np.arange(int(seconds * rate)) / rate
    sf.write(path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), rate, format="FLAC")


def _request(range_header: str | None = None) -> Request:
    headers = [] if range_header is None else [(b"range", range_header.encode())]
    return Request({"type": "http", "method": "GET", "headers": headers})


def test_the_tracks_of_a_recording_play_as_one_stream(tmp_path: Path) -> None:
    _tone(tmp_path / "mic.flac", 1.0)
    _tone(tmp_path / "speakers.flac", 2.0)

    audio = playback_mp3([tmp_path / "mic.flac", tmp_path / "speakers.flac"])

    (tmp_path / "mixed.mp3").write_bytes(audio)
    seconds = len(decode_mono_16k(tmp_path / "mixed.mp3")) / SAMPLE_RATE
    assert seconds == pytest.approx(2.0, abs=0.15)


def test_an_unreadable_track_is_left_out_and_none_readable_fails(tmp_path: Path) -> None:
    _tone(tmp_path / "mic.flac", 1.0)
    _tone(tmp_path / "broken.flac", 1.0)
    cut_flac(tmp_path / "broken.flac", 20)

    assert playback_mp3([tmp_path / "broken.flac", tmp_path / "mic.flac"])
    with pytest.raises(AudioDecodeError):
        playback_mp3([tmp_path / "broken.flac"])


def _store_with_audio(tmp_path: Path) -> RunStore:
    store = RunStore(tmp_path / "runs")
    run_dir = store.folders.run_dir(RUN_ID)
    run_dir.mkdir(parents=True)
    _tone(run_dir / "mic.flac", 1.0)
    track = TrackInfo(
        file="mic.flac", label="Mic", kind=TrackKind.INPUT, device_name="Mic A", sample_rate=48_000
    )
    created = datetime(2026, 11, 26, 9, 30).astimezone()
    info = RunInfo(
        id=RUN_ID, created=created, duration_s=1, state=RecordingState.COMPLETE, tracks=(track,)
    )
    store.save_info(info)
    return store


def test_a_recording_is_mixed_once_while_it_is_listened_to(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    playback = Playback(lambda: store)

    first = playback.mp3(RUN_ID)
    assert playback.mp3(RUN_ID) is first


def test_deleted_audio_and_strange_ids_have_nothing_to_play(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    reply = playback_reply(Playback(lambda: store))
    assert reply(RUN_ID, None).status == 200

    store.audio.delete(RUN_ID)
    assert reply(RUN_ID, None).status == 404
    assert reply("../../etc", None).status == 404
    assert reply("2026-01-01_00-00-00", None).status == 404


@pytest.mark.parametrize(
    ("header", "status", "body", "content_range"),
    [
        (None, 200, b"0123456789", None),
        ("bytes=0-3", 206, b"0123", "bytes 0-3/10"),
        ("bytes=7-", 206, b"789", "bytes 7-9/10"),
        ("bytes=8-99", 206, b"89", "bytes 8-9/10"),
        ("bytes=-2", 206, b"89", "bytes 8-9/10"),
        ("bytes=-20", 206, b"0123456789", "bytes 0-9/10"),
        ("bytes=10-", 416, b"", "bytes */10"),
        ("bytes=5-2", 416, b"", "bytes */10"),
        ("bytes=-0", 416, b"", "bytes */10"),
        ("bytes=-", 200, b"0123456789", None),
        ("bytes=0-1,4-5", 200, b"0123456789", None),
        ("items=0-1", 200, b"0123456789", None),
    ],
)
def test_a_player_reads_any_part_of_the_audio(
    header: str | None, status: int, body: bytes, content_range: str | None
) -> None:
    reply = audio_reply(b"0123456789", header)

    assert (reply.status, reply.body) == (status, body)
    assert reply.headers.get("Content-Range") == content_range
    assert reply.headers["Accept-Ranges"] == "bytes"
    assert reply.headers["Content-Type"] == MP3


def test_a_range_too_long_to_be_real_gets_all_of_the_audio() -> None:
    reply = audio_reply(b"0123456789", "bytes=" + "9" * 5000 + "-")
    assert (reply.status, reply.body) == (200, b"0123456789")


def test_a_track_that_changed_is_mixed_again(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    playback = Playback(lambda: store)
    first = playback.mp3(RUN_ID)

    _tone(store.folders.run_dir(RUN_ID) / "mic.flac", 2.0)

    assert len(playback.mp3(RUN_ID)) > len(first)


def _never_skipped(path: Path, error: AudioDecodeError) -> None:
    raise AssertionError((path, error))


def test_a_recording_without_tracks_mixes_to_silence() -> None:
    assert len(read_mixed([], _never_skipped)) == 0


def test_tracks_without_any_sound_have_nothing_to_play(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    _tone(store.folders.run_dir(RUN_ID) / "mic.flac", 0.0)

    assert playback_reply(Playback(lambda: store))(RUN_ID, None).status == 404


def test_the_window_answers_a_player_with_the_reply_for_its_request() -> None:
    asked: list[tuple[str, str | None]] = []

    def answer(run_id: str, range_header: str | None) -> Reply:
        asked.append((run_id, range_header))
        return Reply(206, b"ab", {"Content-Range": "bytes 0-1/9", "Content-Type": MP3})

    response = endpoint(answer)(RUN_ID, _request("bytes=0-1"))

    assert asked == [(RUN_ID, "bytes=0-1")]
    assert (response.status_code, response.body) == (206, b"ab")
    assert response.headers["content-range"] == "bytes 0-1/9"
    assert response.headers["content-type"] == MP3


def test_the_waveform_follows_the_loudness_of_the_mixed_tracks(tmp_path: Path) -> None:
    rate = 48_000
    t = np.arange(rate) / rate
    loud_then_quiet = np.where(t < 0.5, 0.6, 0.0) * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "mic.flac", loud_then_quiet.astype(np.float32), rate, format="FLAC")

    shape = playback_waveform([tmp_path / "mic.flac"], width=10)

    assert len(shape) == 10
    assert all(peak == pytest.approx(0.6, abs=0.05) for peak in shape[:4])
    assert all(peak < 0.05 for peak in shape[6:])


def test_a_waveform_is_read_once_and_none_once_the_audio_is_deleted(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    playback = Playback(lambda: store)

    first = playback.waveform(RUN_ID, width=40)
    assert len(first) == 40
    assert playback.waveform(RUN_ID, width=40) is first
    assert len(playback.waveform(RUN_ID, width=20)) == 20

    store.audio.delete(RUN_ID)
    with pytest.raises(FileNotFoundError):
        playback.waveform(RUN_ID, width=40)


def test_audio_is_deleted_only_once_nothing_reads_it(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    track = store.folders.run_dir(RUN_ID) / "mic.flac"
    reading, release = threading.Event(), threading.Event()

    def read() -> None:
        with store.audio.reading(RUN_ID):
            reading.set()
            wait_released(release, "the test never let the reader go")

    with threads_end():
        reader = threading.Thread(target=read)
        reader.start()
        assert reading.wait(WAIT_S)
        deleter = threading.Thread(target=store.audio.delete, args=(RUN_ID,))
        deleter.start()
        wait_until(lambda: _being_deleted(store), what="the recording to be deleted")
        assert track.exists()
        release.set()
        joined(deleter)

    assert not track.exists()
    assert store.load_info(RUN_ID).audio_deleted


def _being_deleted(store: RunStore) -> bool:
    try:
        with store.audio.reading(RUN_ID):
            return False
    except FileNotFoundError:
        return True


def test_nothing_reads_audio_while_it_is_deleted(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    playback = Playback(lambda: store)

    with store.audio.released(RUN_ID):
        with pytest.raises(FileNotFoundError, match="is being deleted"):
            playback.waveform(RUN_ID, width=40)
        with pytest.raises(FileNotFoundError, match="is being deleted"):
            playback.mp3(RUN_ID)

    assert len(playback.waveform(RUN_ID, width=40)) == 40


def test_audio_still_read_after_the_wait_is_kept_and_says_why(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    audio = AudioFiles(store, read_wait_s=0)

    with audio.reading(RUN_ID), pytest.raises(RunStoreError, match="still being read"):
        audio.delete(RUN_ID)

    assert (store.folders.run_dir(RUN_ID) / "mic.flac").exists()
    assert not store.load_info(RUN_ID).audio_deleted


def test_a_waveform_measures_how_far_the_audio_swings_either_way(tmp_path: Path) -> None:
    pushed_down = np.full(16_000, -0.5, dtype=np.float32)
    sf.write(tmp_path / "mic.flac", pushed_down, 16_000, format="FLAC")

    shape = playback_waveform([tmp_path / "mic.flac"], width=4)

    assert shape == pytest.approx([0.5] * 4, abs=0.01)


def test_the_envelope_holds_a_hundred_peaks_a_second_of_the_mixed_tracks(tmp_path: Path) -> None:
    rate = 48_000
    t = np.arange(rate) / rate
    loud_then_quiet = np.where(t < 0.5, 0.6, 0.0) * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "mic.flac", loud_then_quiet.astype(np.float32), rate, format="FLAC")

    shape = playback_envelope([tmp_path / "mic.flac"])

    assert len(shape) == ENVELOPE_PER_SECOND
    assert all(peak == pytest.approx(0.6, abs=0.05) for peak in shape[2:48])
    assert all(peak < 0.05 for peak in shape[52:])


def test_a_part_of_the_envelope_is_drawn_in_as_many_columns_as_asked() -> None:
    shape = (np.arange(1000) / 1000).astype(np.float32)

    assert view_columns(shape, 2.0, 4.0, width=4) == pytest.approx([0.249, 0.299, 0.349, 0.399])
    assert len(view_columns(shape, 0.0, 0.5, width=10)) == 10
    assert view_columns(shape, 20.0, 30.0, width=10) == []


def test_a_part_shorter_than_its_columns_is_stretched_to_fill_them() -> None:
    shape = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    assert view_columns(shape, 0.0, 0.02, width=4) == pytest.approx([0.1, 0.1, 0.2, 0.2])


def test_audio_shorter_than_the_part_shown_fills_only_its_share() -> None:
    shape = np.full(100, 0.5, dtype=np.float32)

    assert view_columns(shape, 0.0, 4.0, width=8) == pytest.approx([0.5, 0.5])
    assert view_columns(shape, 0.5, 1.5, width=4) == pytest.approx([0.5, 0.5])


def test_the_envelope_of_a_recording_is_read_once_while_it_is_edited(tmp_path: Path) -> None:
    store = _store_with_audio(tmp_path)
    playback = Playback(lambda: store)

    first = playback.envelope(RUN_ID)

    assert playback.envelope(RUN_ID) is first
    assert len(first) == ENVELOPE_PER_SECOND


def test_the_envelope_of_tracks_without_audio_says_so(tmp_path: Path) -> None:
    sf.write(tmp_path / "mic.flac", np.zeros(0, dtype=np.float32), 16_000, format="FLAC")

    with pytest.raises(AudioDecodeError, match="no audio to play"):
        playback_envelope([tmp_path / "mic.flac"])
