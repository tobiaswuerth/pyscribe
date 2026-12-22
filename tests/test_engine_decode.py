from pathlib import Path

import numpy as np
import pytest
from engine_pipeline_helpers import write_tone
from fake_engine_libs import FakeAsr, FakeOnnxAsr, FakeSegment, no_fetch
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pyscribe.domain.transcript import Word
from pyscribe.domain.transcription import preset
from pyscribe.engine import parakeet
from pyscribe.engine.audio_io import SAMPLE_RATE, Audio, AudioDecodeError, decode_mono_16k, mix_down
from pyscribe.engine.hardware import Processor
from pyscribe.engine.tokens import words_from_tokens


def test_decode_resamples_and_downmixes(tmp_path: Path) -> None:
    path = tmp_path / "Aufnahme ü.flac"
    write_tone(path, 2.0)

    audio = decode_mono_16k(path)

    assert audio.dtype == np.float32
    assert abs(len(audio) - 2 * SAMPLE_RATE) <= 32
    assert 0.1 < float(np.abs(audio).max()) < 0.3


def test_decode_reads_a_flac_whose_writer_was_killed(tmp_path: Path) -> None:
    path = tmp_path / "killed.flac"
    write_tone(path, 3.0)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) * 2 // 3])

    audio = decode_mono_16k(path)

    assert 1.0 * SAMPLE_RATE < len(audio) < 3.0 * SAMPLE_RATE


def test_decode_rejects_non_audio(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(AudioDecodeError, match=r"notes\.txt"):
        decode_mono_16k(path)


def test_words_from_tokens_joins_subwords() -> None:
    tokens = [" Die", " W", "iss", "ens", "chaft", ",", " ja"]
    starts = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]

    words = words_from_tokens(tokens, starts, segment_start=10.0, segment_end=11.5)

    assert [(w.text, w.start, w.end) for w in words] == [
        ("Die", 10.0, 10.2),
        ("Wissenschaft,", 10.2, 11.0),
        ("ja", 11.0, 11.5),
    ]


def test_words_from_tokens_drops_blank_words() -> None:
    words = words_from_tokens([" ", " a"], [0.0, 0.5], segment_start=0.0, segment_end=1.0)

    assert [(w.text, w.start, w.end) for w in words] == [("a", 0.5, 1.0)]


def test_words_from_tokens_handles_empty_input() -> None:
    assert words_from_tokens([], [], 0.0, 1.0) == []


tracks_st = st.lists(
    arrays(np.float32, st.integers(0, 50), elements=st.floats(-1, 1, allow_nan=False, width=32)),
    max_size=5,
)


@given(tracks_st)
def test_mix_is_as_long_as_the_longest_track_and_never_clips(tracks: list[Audio]) -> None:
    mixed = mix_down(iter(tracks))

    assert len(mixed) == max((len(t) for t in tracks), default=0)
    assert float(np.abs(mixed).max(initial=0.0)) <= 1.0 + 1e-6
    assert mixed.dtype == np.float32


@given(tracks_st.filter(lambda ts: len(ts) == 1))
def test_mix_of_one_track_is_that_track(tracks: list[Audio]) -> None:
    np.testing.assert_array_equal(mix_down(tracks), tracks[0])


def test_samples_that_are_no_number_spoil_only_themselves() -> None:
    long = np.full(60 * SAMPLE_RATE + 4, 0.5, dtype=np.float32)
    long[:3] = long[-3:] = [np.nan, np.inf, -np.inf]

    mixed = mix_down([long])

    assert mixed[:4].tolist() == [0.0, 1.0, -1.0, 0.5]
    assert mixed[-4:].tolist() == [0.5, 0.0, 1.0, -1.0]


def test_mix_adds_quiet_tracks_without_scaling() -> None:
    a = np.full(4, 0.25, dtype=np.float32)
    b = np.full(2, 0.5, dtype=np.float32)

    np.testing.assert_allclose(mix_down([a, b]), [0.75, 0.75, 0.25, 0.25])


@given(
    st.lists(
        st.tuples(st.sampled_from([" a", "b", " c", "d"]), st.floats(allow_subnormal=False)),
        max_size=12,
    ),
    st.floats(-1e6, 1e6),
    st.floats(-1e6, 1e6),
)
def test_words_lie_in_their_segment_in_order_whatever_times_the_model_gives(
    tokens: list[tuple[str, float]], segment_start: float, segment_end: float
) -> None:
    words = words_from_tokens(
        [token for token, _ in tokens], [at for _, at in tokens], segment_start, segment_end
    )

    low, high = sorted((segment_start, segment_end))
    assert all(low <= word.start <= word.end <= high for word in words)
    assert [word.start for word in words] == sorted(word.start for word in words)


_ANY_TIME = st.floats(allow_subnormal=False)


@given(
    st.lists(
        st.tuples(
            _ANY_TIME, _ANY_TIME, st.lists(st.tuples(st.sampled_from([" a", "b"]), _ANY_TIME))
        ),
        max_size=6,
    )
)
@example([(0.0, 3.0, [(" a", 0.0), (" a", 2.5)]), (1.0, 4.0, [(" a", 0.0)])])  # segments overlap
def test_parakeet_words_lie_in_the_audio_in_order_whatever_times_the_model_gives(
    segments: list[tuple[float, float, list[tuple[str, float]]]],
) -> None:
    progress: list[float] = []

    words = _parakeet_words(
        [
            FakeSegment(start, end, [text for text, _ in tokens], [at for _, at in tokens])
            for start, end, tokens in segments
        ],
        progress,
    )

    assert all(0.0 <= word.start <= word.end <= 4.0 for word in words)
    assert [word.start for word in words] == sorted(word.start for word in words)
    assert all(0.0 <= fraction <= 1.0 for fraction in progress)


def test_parakeet_spreads_untimed_words_over_the_part_of_a_segment_in_the_audio() -> None:
    words = _parakeet_words([FakeSegment(-2.0, 2.0, [" a", " b"], None)], [])

    assert [(word.start, word.end) for word in words] == [(0.0, 1.0), (1.0, 2.0)]


def _parakeet_words(segments: list[FakeSegment], progress: list[float]) -> list[Word]:
    fake = FakeOnnxAsr(FakeAsr(segments))
    recognizer = parakeet.ParakeetRecognizer(
        preset("parakeet-cpu"),
        Processor.CPU,
        lambda *_: None,
        load=parakeet.asr_loader(fake.load_model, fake.load_vad),
        fetch=no_fetch,
    )
    audio = np.zeros(4 * SAMPLE_RATE, dtype=np.float32)
    return recognizer.transcribe(audio, "en", progress.append)
