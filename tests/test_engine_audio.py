"""Audio decoding and probing against fake PyAV containers (and real files where simple)."""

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
    AudioDecodeError,
    decode_mono_16k,
    decoded_duration,
    probe,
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
    assert peak < 100 * frame_bytes  # a few frames at a time, not all 3000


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
