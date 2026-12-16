import pytest
from pydantic import ValidationError

from pyscribe.domain.transcription import (
    LANGUAGES,
    PRESETS,
    TranscriptionOptions,
    default_preset,
    preset,
)


def test_every_preset_is_resolvable_and_ids_are_unique() -> None:
    ids = [p.id for p in PRESETS]

    assert len(ids) == len(set(ids))
    assert all(preset(i).id == i for i in ids)


def test_every_preset_label_ends_with_the_name_of_its_model() -> None:
    assert all(p.label.endswith(f" - {p.name}") for p in PRESETS)


def test_unknown_preset_lists_the_choices() -> None:
    with pytest.raises(ValueError, match="german-turbo"):
        preset("nope")


def test_options_reject_unknown_model() -> None:
    with pytest.raises(ValidationError, match="Unknown model preset"):
        TranscriptionOptions(model="nope")


def test_settings_written_with_speaker_bounds_still_load() -> None:
    """Bounds were removed (counting is always automatic); older settings files keep working."""
    legacy = '{"model": "german-turbo", "min_speakers": 2, "max_speakers": null}'

    assert TranscriptionOptions.model_validate_json(legacy) == TranscriptionOptions()


def test_defaults_are_german_with_diarization() -> None:
    options = TranscriptionOptions()

    assert options.language == "de"
    assert options.diarize


def test_every_language_has_a_default_model_for_it() -> None:
    for language in LANGUAGES:
        assert language in preset(default_preset(language)).languages


def test_model_must_support_the_language() -> None:
    with pytest.raises(ValidationError, match="English"):
        TranscriptionOptions(model="german-turbo", language="en")


def test_unknown_language_lists_the_choices() -> None:
    with pytest.raises(ValidationError, match="de, en"):
        TranscriptionOptions(language="fr")


def test_options_without_a_model_take_the_default_model_of_their_language() -> None:
    assert TranscriptionOptions(language="en").model == default_preset("en")


def test_options_without_a_language_take_the_first_their_model_lists() -> None:
    model = "multilingual-large-v3"

    assert TranscriptionOptions(model=model).language == preset(model).languages[0] == "de"
