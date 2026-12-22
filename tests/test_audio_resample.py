import numpy as np
import numpy.typing as npt
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pyscribe.audio.resample import LinearResampler


def _sine(seconds: float, rate: int, hertz: float = 440.0) -> npt.NDArray[np.float32]:
    t = np.arange(round(seconds * rate)) / rate
    return np.sin(2 * np.pi * hertz * t).astype(np.float32)


def _in_blocks(
    resampler: LinearResampler, audio: npt.NDArray[np.float32], block: int
) -> npt.NDArray[np.float32]:
    pieces = [resampler(audio[i : i + block]) for i in range(0, len(audio), block)]
    return np.concatenate(pieces)


@pytest.mark.parametrize(
    ("source", "target"), [(44_100, 48_000), (16_000, 48_000), (96_000, 48_000)]
)
def test_a_tone_keeps_its_pitch_and_its_length(source: int, target: int) -> None:
    out = _in_blocks(LinearResampler(source, target), _sine(1.0, source), block=source // 50)

    assert len(out) == pytest.approx(target, abs=2)
    expected = _sine(1.0, target)[: len(out)]
    # Linear interpolation is not exact, but a 440 Hz tone is far below the Nyquist rate.
    assert np.abs(out[5:-5] - expected[5:-5]).max() < 0.05


@example(blocks=[1, 1], source=96_000)  # the second block ends before the next output sample
@example(blocks=[28, 109, 266, 186], source=44_100)
@given(
    blocks=st.lists(st.integers(min_value=1, max_value=2000), min_size=1, max_size=20),
    source=st.sampled_from([8_000, 16_000, 44_100, 48_000, 96_000]),
)
def test_the_block_boundaries_do_not_change_the_result(blocks: list[int], source: int) -> None:
    audio = _sine(sum(blocks) / source, source)
    whole = LinearResampler(source, 48_000)(audio)

    split = LinearResampler(source, 48_000)
    start, pieces = 0, []
    for size in blocks:
        pieces.append(split(audio[start : start + size]))
        start += size

    np.testing.assert_allclose(np.concatenate(pieces), whole, atol=1e-6)


def test_an_empty_block_gives_an_empty_block_and_changes_nothing() -> None:
    resampler = LinearResampler(44_100, 48_000)
    audio = _sine(0.1, 44_100)
    expected = LinearResampler(44_100, 48_000)(audio)

    assert len(resampler(np.zeros(0, dtype=np.float32))) == 0

    np.testing.assert_allclose(resampler(audio), expected)


def test_the_same_rate_passes_the_audio_through_unchanged() -> None:
    audio = _sine(0.1, 48_000)

    np.testing.assert_allclose(LinearResampler(48_000, 48_000)(audio), audio, atol=1e-6)
