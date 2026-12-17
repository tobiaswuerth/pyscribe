import logging
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf
from fake_engine_libs import FRAME_SAMPLES, FakeContainer, FakePacket, audio_frame

from pyscribe.engine import audio_io
from pyscribe.engine.audio_io import (
    SAMPLE_RATE,
    Audio,
    AudioDecodeError,
    decode_mono_16k,
    decoded_duration,
    probe,
    read_mixed,
)


def _open_returning(monkeypatch: pytest.MonkeyPatch, container: FakeContainer) -> None:
    monkeypatch.setattr(av, "open", lambda _path: container)


def _write_flac(path: Path, seconds: int, rate: int = SAMPLE_RATE) -> None:
    sf.write(path, np.zeros(seconds * rate, dtype=np.float32), rate, format="FLAC")


def test_decode_skips_and_logs_damaged_packets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    packets = [
        FakePacket([audio_frame()]),
        FakePacket([], error=av.InvalidDataError(1, "truncated")),
        FakePacket([audio_frame()]),
    ]
    _open_returning(monkeypatch, FakeContainer(packets, rates=[SAMPLE_RATE]))

    with caplog.at_level(logging.WARNING, logger=audio_io.logger.name):
        audio = decode_mono_16k(Path("recording.flac"))

    assert len(audio) == 2 * FRAME_SAMPLES
    assert audio.dtype == np.float32
    assert float(audio.max()) == pytest.approx(0.25)
    assert "Skipped 1 damaged audio packet(s) in recording.flac" in caplog.text


def test_decode_without_damage_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _open_returning(monkeypatch, FakeContainer([FakePacket([audio_frame()])], rates=[SAMPLE_RATE]))

    with caplog.at_level(logging.WARNING, logger=audio_io.logger.name):
        decode_mono_16k(Path("recording.flac"))

    assert caplog.text == ""


def test_decode_of_a_file_without_packets_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    _open_returning(monkeypatch, FakeContainer([], rates=[SAMPLE_RATE]))

    audio = decode_mono_16k(Path("empty.flac"))

    assert audio.dtype == np.float32
    assert len(audio) == 0


@pytest.mark.parametrize("function", [decode_mono_16k, probe])
def test_files_without_an_audio_stream_are_rejected(
    monkeypatch: pytest.MonkeyPatch, function: Callable[[Path], object]
) -> None:
    _open_returning(monkeypatch, FakeContainer([], rates=[]))

    with pytest.raises(AudioDecodeError, match=r"clip\.mp4 contains no audio stream"):
        function(Path("clip.mp4"))


def test_probe_reads_duration_and_rate_from_the_header(tmp_path: Path) -> None:
    path = tmp_path / "three.flac"
    _write_flac(path, 3, rate=8_000)

    duration, rate = probe(path)

    assert duration == pytest.approx(3.0, abs=0.01)
    assert rate == 8_000


def test_probe_decodes_when_the_header_has_no_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    packets = [FakePacket([audio_frame()])]
    _open_returning(monkeypatch, FakeContainer(packets, rates=[44_100], duration=None))

    duration, rate = probe(Path("live.flac"))

    assert duration == pytest.approx(FRAME_SAMPLES / SAMPLE_RATE)
    assert rate == 44_100


def test_probe_of_a_file_without_a_duration_does_not_hold_the_decoded_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = 3_000  # 12 MB of float32 samples if all of it were kept
    packets = [FakePacket([audio_frame()]) for _ in range(frames)]
    _open_returning(monkeypatch, FakeContainer(packets, rates=[SAMPLE_RATE], duration=None))
    frame_bytes = FRAME_SAMPLES * 4

    tracemalloc.start()
    try:
        duration, _ = probe(Path("live.flac"))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert duration == pytest.approx(frames * FRAME_SAMPLES / SAMPLE_RATE)
    assert peak < 100 * frame_bytes


LONG_FRAMES = 3_000


def _long_track(
    monkeypatch: pytest.MonkeyPatch, *, stated_frames: int | None, compressed: int = 1
) -> int:
    packets = [FakePacket([audio_frame()]) for _ in range(LONG_FRAMES)]
    duration = (
        None
        if stated_frames is None
        else stated_frames * FRAME_SAMPLES * av.time_base // SAMPLE_RATE
    )
    track_bytes = LONG_FRAMES * FRAME_SAMPLES * 4
    size = track_bytes // compressed
    container = FakeContainer(packets, rates=[SAMPLE_RATE], duration=duration, size=size)
    _open_returning(monkeypatch, container)
    return track_bytes


def _with_peak(work: Callable[[], Audio]) -> tuple[Audio, int]:
    tracemalloc.start()
    try:
        done = work()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return done, peak


@pytest.mark.parametrize(
    "stated_frames", [None, 1, LONG_FRAMES - 1, LONG_FRAMES, 2 * LONG_FRAMES, 10**12]
)
def test_a_track_decodes_whole_whatever_length_its_header_states(
    monkeypatch: pytest.MonkeyPatch, stated_frames: int | None
) -> None:
    _long_track(monkeypatch, stated_frames=stated_frames)

    audio = decode_mono_16k(Path("long.flac"))

    assert audio.dtype == np.float32
    assert audio.shape == (LONG_FRAMES * FRAME_SAMPLES,)
    assert bool((audio == np.float32(0.25)).all())


@pytest.mark.parametrize("compressed", [1, audio_io.MOST_DECODED_PER_FILE_BYTE])
def test_decoding_a_track_needs_about_its_own_size_in_memory(
    monkeypatch: pytest.MonkeyPatch, compressed: int
) -> None:
    track_bytes = _long_track(monkeypatch, stated_frames=LONG_FRAMES, compressed=compressed)

    audio, peak = _with_peak(lambda: decode_mono_16k(Path("long.flac")))

    assert audio.nbytes == track_bytes
    assert peak < 1.2 * track_bytes


def test_mixing_tracks_needs_memory_for_the_mix_and_one_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    track_bytes = _long_track(monkeypatch, stated_frames=LONG_FRAMES)
    tracks = [Path("mic.flac"), Path("speakers.flac"), Path("headset.flac")]

    mixed, peak = _with_peak(
        lambda: read_mixed(tracks, lambda _path, error: pytest.fail(str(error)))
    )

    assert mixed.nbytes == track_bytes
    assert peak < 2.2 * track_bytes


def test_probe_reports_an_unknown_rate_as_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    _open_returning(monkeypatch, FakeContainer([], rates=[None], duration=None))

    assert probe(Path("odd.flac")) == (0.0, 0)


def test_probe_rejects_files_ffmpeg_cannot_open(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(AudioDecodeError, match=r"Cannot read .*notes\.txt"):
        probe(path)


def test_decoded_duration_counts_the_samples_that_decode(tmp_path: Path) -> None:
    path = tmp_path / "two.flac"
    _write_flac(path, 2)

    assert decoded_duration(path) == pytest.approx(2.0, abs=0.01)
