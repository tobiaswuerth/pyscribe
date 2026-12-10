import numpy as np
import numpy.typing as npt
import pytest
from fake_audio_libs import one_hot
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from pyscribe.audio.mixdown import downmix

TONE = (0.5 * np.sin(np.linspace(0, 40, 960))).astype(np.float32)


def _rms(signal: npt.NDArray[np.float32]) -> float:
    return float(np.sqrt(np.mean(np.square(signal))))


def test_a_signal_on_one_channel_keeps_its_level() -> None:
    mono = downmix(one_hot(8, 5, TONE))

    assert mono == pytest.approx(TONE)


def test_channels_that_carry_the_same_signal_do_not_add_up_or_clip() -> None:
    frames = np.tile(TONE[:, None], (1, 8))

    mono = downmix(frames)

    assert mono == pytest.approx(TONE, abs=1e-6)
    assert np.abs(mono).max() <= np.abs(TONE).max() + 1e-6


def test_the_noise_of_unused_inputs_hardly_changes_the_level() -> None:
    frames = one_hot(8, 2, TONE)
    frames += np.random.default_rng(1).normal(0, 0.0005, frames.shape).astype(np.float32)

    assert 20 * np.log10(_rms(downmix(frames)) / _rms(TONE)) == pytest.approx(0.0, abs=0.1)


def test_stereo_is_the_plain_average_so_panned_sound_keeps_a_steady_level() -> None:
    """Weights that follow the loudness would change from block to block as the sound pans."""
    quiet = (TONE / 10).astype(np.float32)

    mono = downmix(np.stack([TONE, quiet], axis=1))

    assert mono == pytest.approx((TONE + quiet) / 2, abs=1e-6)


def test_the_louder_of_several_different_channels_dominates_the_mix() -> None:
    quiet = (TONE / 10).astype(np.float32)
    frames = np.stack([TONE, quiet, np.zeros_like(TONE)], axis=1)

    mono = downmix(frames)

    assert _rms(mono) == pytest.approx(_rms(TONE) * (10 + 0.1) / 11, rel=0.02)


def test_a_mono_block_is_returned_as_it_is() -> None:
    assert downmix(TONE[:, None]) == pytest.approx(TONE)


def test_silence_stays_silence() -> None:
    assert not downmix(np.zeros((960, 4), dtype=np.float32)).any()


def test_a_block_without_frames_gives_a_block_without_frames() -> None:
    mono = downmix(np.zeros((0, 4), dtype=np.float32))

    assert mono.shape == (0,)
    assert mono.dtype == np.float32


@given(
    arrays(
        np.float32,
        st.tuples(st.integers(1, 64), st.integers(1, 8)),
        elements=st.floats(-1.0, 1.0, width=32),
    )
)
def test_the_mix_is_float32_and_never_louder_than_the_loudest_channel(
    frames: npt.NDArray[np.float32],
) -> None:
    mono = downmix(frames)

    assert mono.dtype == np.float32
    assert mono.shape == (len(frames),)
    assert np.abs(mono).max() <= np.abs(frames).max() + 1e-6


@pytest.mark.parametrize("channels", [1, 2, 8])
def test_samples_a_driver_garbled_are_silence_or_full_scale_and_spare_the_rest(
    channels: int,
) -> None:
    frames = np.tile(TONE[:, None], (1, channels))
    frames[10, :] = np.nan
    frames[20, 0] = np.inf
    frames[30, 0] = -np.inf
    frames[40, :] = 3e38
    frames[50, 0] = -1e30

    mono = downmix(frames)

    assert np.isfinite(mono).all()
    assert np.abs(mono).max() <= 1.0
    assert mono[10] == 0.0
    assert mono[100] == pytest.approx(TONE[100], abs=1e-6)


@pytest.mark.parametrize("channels", range(1, 65))
def test_channels_at_full_scale_mix_to_full_scale_and_no_further(channels: int) -> None:
    frames = np.ones((4, channels), dtype=np.float32)
    frames[2:] = -1.0

    mono = downmix(frames)

    assert np.abs(mono).max() <= 1.0
    assert mono.tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0], abs=1e-6)
