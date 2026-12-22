import io
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from engine_pipeline_helpers import cut_flac

from pyscribe.audio.export import export_rate, write_mix
from pyscribe.domain.cuts import Cut
from pyscribe.domain.notes import audio_file_name
from pyscribe.domain.runs import TrackInfo, TrackKind
from pyscribe.engine.audio_io import Audio, AudioDecodeError


def _write(path: Path, samples: Audio, rate: int) -> None:
    sf.write(path, samples.astype(np.float32), rate, format="FLAC")


def _tone(seconds: float, rate: int, loudness: float = 0.3) -> Audio:
    t = np.arange(int(seconds * rate)) / rate
    return (loudness * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def _mixed(paths: list[Path], cuts: tuple[Cut, ...] = (), rate: int = 48_000) -> Audio:
    out = io.BytesIO()
    skipped: list[Path] = []
    write_mix(paths, cuts, out, rate=rate, skipped=lambda path, _: skipped.append(path))
    assert skipped == []
    out.seek(0)
    audio, read_rate = sf.read(out, dtype="float32")
    assert read_rate == rate
    return np.asarray(audio, dtype=np.float32)


def test_the_tracks_are_mixed_into_one_file_as_long_as_the_longest(tmp_path: Path) -> None:
    _write(tmp_path / "mic.flac", _tone(1.0, 48_000), 48_000)
    _write(tmp_path / "speakers.flac", _tone(2.0, 44_100), 44_100)

    audio = _mixed([tmp_path / "mic.flac", tmp_path / "speakers.flac"])

    assert len(audio) / 48_000 == pytest.approx(2.0, abs=0.1)


def test_the_parts_excluded_are_left_out_of_the_file(tmp_path: Path) -> None:
    rate = 16_000
    loud_middle = np.concatenate([_tone(2, rate, 0.1), _tone(2, rate, 0.9), _tone(2, rate, 0.1)])
    _write(tmp_path / "mic.flac", loud_middle, rate)

    audio = _mixed([tmp_path / "mic.flac"], (Cut(start_s=2.0, end_s=4.0),), rate=rate)

    assert len(audio) / rate == pytest.approx(4.0, abs=0.1)
    assert float(np.abs(audio).max()) < 0.3


def test_a_part_excluded_across_several_blocks_and_at_the_end_is_left_out(
    tmp_path: Path,
) -> None:
    rate = 8_000
    _write(tmp_path / "mic.flac", _tone(30.0, rate), rate)
    cuts = (
        Cut(start_s=1.0, end_s=2.0),
        Cut(start_s=5.0, end_s=25.0),
        Cut(start_s=29.0, end_s=40.0),
    )

    audio = _mixed([tmp_path / "mic.flac"], cuts, rate=rate)

    assert len(audio) / rate == pytest.approx(8.0, abs=0.1)


def test_tracks_are_added_up_and_a_loud_sum_is_held_at_full_scale(tmp_path: Path) -> None:
    for name, loudness in (("a", 0.3), ("b", 0.3), ("c", 0.8), ("d", 0.8)):
        _write(tmp_path / f"{name}.flac", _tone(1.0, 16_000, loudness), 16_000)

    quiet = _mixed([tmp_path / "a.flac", tmp_path / "b.flac"], rate=16_000)
    loud = _mixed([tmp_path / "c.flac", tmp_path / "d.flac"], rate=16_000)

    assert float(np.abs(quiet).max()) == pytest.approx(0.6, abs=0.05)
    assert float(np.abs(loud).max()) == pytest.approx(1.0, abs=0.1)


def test_an_unreadable_track_is_left_out_and_none_readable_fails(tmp_path: Path) -> None:
    _write(tmp_path / "mic.flac", _tone(1.0, 16_000), 16_000)
    _write(tmp_path / "broken.flac", _tone(1.0, 16_000), 16_000)
    cut_flac(tmp_path / "broken.flac", 20)
    skipped: list[Path] = []

    write_mix(
        [tmp_path / "broken.flac", tmp_path / "mic.flac"],
        (),
        io.BytesIO(),
        rate=16_000,
        skipped=lambda path, _: skipped.append(path),
    )

    assert skipped == [tmp_path / "broken.flac"]
    with pytest.raises(AudioDecodeError):
        write_mix([tmp_path / "broken.flac"], (), io.BytesIO(), rate=16_000, skipped=print)


def test_tracks_that_hold_no_audio_are_refused(tmp_path: Path) -> None:
    _write(tmp_path / "empty.flac", np.zeros(0, dtype=np.float32), 16_000)

    with pytest.raises(AudioDecodeError, match="no audio"):
        write_mix([tmp_path / "empty.flac"], (), io.BytesIO(), rate=16_000, skipped=print)


@pytest.mark.parametrize(
    ("rates", "chosen"),
    [((48_000,), 48_000), ((16_000, 44_100), 44_100), ((96_000,), 48_000), ((1000,), 8_000)],
)
def test_the_file_keeps_the_quality_of_its_best_track(rates: tuple[int, ...], chosen: int) -> None:
    tracks = tuple(
        TrackInfo(
            file=f"t{n}.flac",
            label="Mic",
            kind=TrackKind.INPUT,
            device_name="Mic",
            sample_rate=rate,
        )
        for n, rate in enumerate(rates)
    )

    assert export_rate(tracks) == chosen


def test_the_audio_is_named_like_its_note() -> None:
    created = datetime(2026, 11, 26, 9, 30).astimezone()

    assert audio_file_name("Weekly sync: plans", created) == "20261126 - Weekly sync plans.mp3"
    assert audio_file_name("", created) == "20261126.mp3"


def _clicks(audio: Audio, rate: int) -> list[float]:
    loud = np.flatnonzero(np.abs(audio) > 0.5)
    starts = loud[np.concatenate(([True], np.diff(loud) > rate // 10))]
    return [float(start) / rate for start in starts]


def test_no_sound_is_lost_or_moved_between_blocks(tmp_path: Path) -> None:
    rate = 16_000
    quiet = _tone(25.0, rate, 0.05)
    for second in (1.0, 10.5, 21.0):
        at = round(second * rate)
        quiet[at : at + rate // 50] = 0.9
    _write(tmp_path / "mic.flac", quiet, rate)

    first, second, third = _clicks(_mixed([tmp_path / "mic.flac"], rate=rate), rate)

    assert second - first == pytest.approx(9.5, abs=0.01)
    assert third - first == pytest.approx(20.0, abs=0.01)


def test_parts_excluded_that_leave_nothing_are_refused(tmp_path: Path) -> None:
    _write(tmp_path / "mic.flac", _tone(2.0, 16_000), 16_000)

    with pytest.raises(AudioDecodeError, match="leave none of the audio"):
        write_mix(
            [tmp_path / "mic.flac"],
            (Cut(start_s=0.0, end_s=100.0),),
            io.BytesIO(),
            rate=16_000,
            skipped=print,
        )
