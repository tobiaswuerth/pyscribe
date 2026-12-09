"""The checks run by name, from the command line too."""

import importlib
import runpy
import sys
from pathlib import Path

import pytest

from tools.checks import CHECKS, run


def test_run_reports_problems_and_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def clean(root: Path) -> list[str]:
        del root
        return []

    def dirty(root: Path) -> list[str]:
        return [f"problem in {root.name}"]

    checks = {"clean": clean, "dirty": dirty}

    assert run(checks, ["clean"], tmp_path) == 0
    assert run(checks, ["clean", "dirty"], tmp_path) == 1
    assert capsys.readouterr().err == f"problem in {tmp_path.name}\n"
    assert run(checks, ["nope"], tmp_path) == 2
    assert run(checks, [], tmp_path) == 2
    assert "Name a check: clean, dirty." in capsys.readouterr().err


def test_the_command_line_runs_the_checks_it_is_given_by_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["tools", "nope"])

    with pytest.raises(SystemExit) as exited:
        runpy.run_module("tools", run_name="__main__")

    assert exited.value.code == 2
    assert f"Name a check: {', '.join([*CHECKS, 'stubs'])}." in capsys.readouterr().err


def test_importing_the_entry_point_runs_nothing() -> None:
    assert importlib.import_module("tools.__main__").run is run
