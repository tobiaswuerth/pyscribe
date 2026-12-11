import importlib
import runpy
import sys
from collections.abc import Callable
from importlib.metadata import version

import pytest

from pyscribe import app
from pyscribe.worker import server


@pytest.mark.parametrize(
    ("main", "name"), [(app.main, "pyscribe"), (server.main, "pyscribe-worker")]
)
def test_the_commands_report_their_name_and_the_installed_version(
    main: Callable[[list[str]], None], name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--version"])

    assert exited.value.code == 0
    assert capsys.readouterr().out.split() == [name, version("pyscribe-app")]


def test_python_dash_m_pyscribe_runs_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["pyscribe", "--version"])
    # `python -m` runs the module fresh; an import of it by an earlier test must not count.
    monkeypatch.delitem(sys.modules, "pyscribe.__main__", raising=False)

    with pytest.raises(SystemExit) as exited:
        runpy.run_module("pyscribe.__main__", run_name="__main__")

    assert exited.value.code == 0
    assert capsys.readouterr().out.startswith("pyscribe ")


def test_importing_the_main_module_starts_nothing() -> None:
    module = importlib.import_module("pyscribe.__main__")

    assert module.main is app.main


def test_the_usage_line_names_the_command_even_when_run_with_python_dash_m(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["__main__.py"])

    with pytest.raises(SystemExit):
        app.main(["--help"])

    assert capsys.readouterr().out.startswith("usage: pyscribe ")
