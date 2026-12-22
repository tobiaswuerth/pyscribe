import json
import logging
from base64 import b64encode
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fake_core import stored_run

from pyscribe.domain.transcript import AudioStamp
from pyscribe.domain.wave import StoredWave
from pyscribe.storage.waves import Waves

NOW = datetime(2026, 11, 26, 9, 30, tzinfo=UTC)
AUDIO = (AudioStamp(file="01-mic.flac", size=12, modified_ns=5),)
WAVE = StoredWave(audio=AUDIO, per_second=100, loudest=0.5, peaks=b64encode(bytes([0, 128, 255])))


@pytest.fixture
def kept(tmp_path: Path) -> tuple[Waves, str, Path]:
    store, run_id = stored_run(tmp_path, NOW)
    waves = Waves(store.folders)
    waves.keep(run_id, WAVE)
    return waves, run_id, store.folders.run_dir(run_id) / "waveform.json"


def test_a_kept_wave_is_read_back_for_the_audio_it_was_made_of(
    kept: tuple[Waves, str, Path],
) -> None:
    waves, run_id, _ = kept

    wave = waves.of(run_id, AUDIO, per_second=100)

    assert wave == WAVE
    assert wave.peaks == bytes([0, 128, 255])


@pytest.mark.parametrize("change", [{"size": 13}, {"modified_ns": 6}, {"file": "02-mic.flac"}])
def test_a_wave_of_other_audio_is_not_used(
    kept: tuple[Waves, str, Path], change: dict[str, object]
) -> None:
    waves, run_id, _ = kept
    changed = AUDIO[0].model_copy(update=change)

    assert waves.of(run_id, (changed,), per_second=100) is None
    assert waves.of(run_id, (*AUDIO, changed), per_second=100) is None


def test_a_wave_drawn_finer_or_coarser_is_not_used(kept: tuple[Waves, str, Path]) -> None:
    waves, run_id, _ = kept

    assert waves.of(run_id, AUDIO, per_second=50) is None


@pytest.mark.parametrize(
    "change",
    [
        {"loudest": "NaN"},
        {"loudest": "Infinity"},
        {"loudest": -0.5},
        {"loudest": 1e39},
        {"peaks": "A"},
        {"audio": "gone"},
    ],
    ids=["no number", "endless", "negative", "louder than audio is", "no peaks", "no audio"],
)
def test_a_damaged_wave_is_passed_over(
    kept: tuple[Waves, str, Path], change: dict[str, object], caplog: pytest.LogCaptureFixture
) -> None:
    waves, run_id, file = kept
    file.write_text(json.dumps(json.loads(file.read_text("utf-8")) | change), encoding="utf-8")

    assert waves.of(run_id, AUDIO, per_second=100) is None
    assert f"Passing over the wave of {run_id}" in caplog.text


@pytest.mark.parametrize("content", [b"{", b"\xff\xfe", b""])
def test_a_wave_file_that_is_no_json_is_passed_over(
    kept: tuple[Waves, str, Path], content: bytes
) -> None:
    waves, run_id, file = kept
    file.write_bytes(content)

    assert waves.of(run_id, AUDIO, per_second=100) is None


def test_a_recording_without_a_wave_has_none_and_says_nothing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = stored_run(tmp_path, NOW)

    with caplog.at_level(logging.DEBUG):
        assert Waves(store.folders).of(run_id, AUDIO, per_second=100) is None

    assert caplog.records == []


def test_a_wave_that_cannot_be_kept_is_logged_and_makes_no_folder(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store, run_id = stored_run(tmp_path, NOW)
    store.folders.delete(run_id)

    Waves(store.folders).keep(run_id, WAVE)

    assert f"Could not keep the wave of {run_id}" in caplog.text
    assert not store.folders.run_dir(run_id).exists()
