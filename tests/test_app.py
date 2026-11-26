from pathlib import Path

import pytest

from pyscribe.app import main
from pyscribe.storage.instance import hold_instance_lock


def test_second_instance_exits_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = tmp_path / "settings.json"

    with hold_instance_lock(settings), pytest.raises(SystemExit) as exited:
        main(["--settings", str(settings)])

    assert exited.value.code == 1
    assert "already running" in capsys.readouterr().err


def test_damaged_settings_exit_with_an_explanation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = tmp_path / "settings.json"
    settings.write_text("{broken", encoding="utf-8")

    with pytest.raises(SystemExit) as exited:
        main(["--settings", str(settings)])

    assert exited.value.code == 1
    error = capsys.readouterr().err
    assert str(settings) in error
    assert "delete it" in error
