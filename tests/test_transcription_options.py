import pytest
from pydantic import ValidationError

from pyscribe.domain.transcription import PRESETS, TranscriptionOptions, preset


def test_every_preset_is_resolvable_and_ids_are_unique() -> None:
    ids = [p.id for p in PRESETS]

    assert len(ids) == len(set(ids))
    assert all(preset(i).id == i for i in ids)


def test_unknown_preset_lists_the_choices() -> None:
    with pytest.raises(ValueError, match="german-turbo"):
        preset("nope")


def test_options_reject_unknown_model() -> None:
    with pytest.raises(ValidationError, match="Unknown model preset"):
        TranscriptionOptions(model="nope")


def test_options_reject_inverted_speaker_range() -> None:
    with pytest.raises(ValidationError, match="must not exceed"):
        TranscriptionOptions(min_speakers=4, max_speakers=2)


def test_defaults_are_german_with_diarization() -> None:
    options = TranscriptionOptions()

    assert options.language == "de"
    assert options.diarize
