from collections.abc import Callable
from importlib.metadata import version

import pytest

from pyscribe import app
from pyscribe.worker import server


@pytest.mark.parametrize("main", [app.main, server.main], ids=["pyscribe", "pyscribe-worker"])
def test_the_commands_report_the_installed_version(
    main: Callable[[list[str]], None], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--version"])

    assert exited.value.code == 0
    assert capsys.readouterr().out.split() == ["pyscribe", version("pyscribe-app")]
