import json
from pathlib import Path

import pytest

from pyscribe.storage.settings import Settings, SettingsError, SettingsStore


def test_settings_default_when_missing_and_round_trip(tmp_path: Path) -> None:
    store = SettingsStore(tmp_path / "cfg" / "settings.json")
    settings = store.load()
    assert settings == Settings()

    changed = settings.model_copy(update={"save_dir": tmp_path / "Aufnahmen ü"})
    store.save(changed)

    assert store.load() == changed


def test_invalid_settings_file_names_the_file_and_the_fix(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"version": 1, "save_dir": 5, "nope": True}), encoding="utf-8")

    with pytest.raises(SettingsError, match=r"(?s)settings\.json.*delete"):
        SettingsStore(path).load()


def test_settings_saved_in_another_encoding_name_the_file_and_the_fix(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes('{"save_dir": "D:\\\\Aufnahmen für Kurse"}'.encode("cp1252"))  # Notepad, ANSI

    with pytest.raises(SettingsError, match=r"(?s)settings\.json.*delete"):
        SettingsStore(path).load()


@pytest.mark.parametrize("text", ["{not json", "[]", '{"version": 2}'])
def test_a_settings_file_that_is_not_settings_is_an_error_naming_the_file(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(SettingsError, match=r"Cannot read settings file .*settings\.json"):
        SettingsStore(path).load()
