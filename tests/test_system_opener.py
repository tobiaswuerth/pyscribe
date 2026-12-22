import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest

from pyscribe.ui.opener import OPEN_TIMEOUT_S, SystemOpener


@dataclass
class FakeRun:
    failure: subprocess.TimeoutExpired | None = None
    returncode: int = 0
    ran: list[list[str]] = field(default_factory=list[list[str]])

    def __call__(self, args: list[str], *, timeout: float) -> SimpleNamespace:
        assert timeout == OPEN_TIMEOUT_S
        if self.failure is not None:
            raise self.failure
        self.ran.append(args)
        return SimpleNamespace(returncode=self.returncode)


@dataclass
class FakeShell:
    started: list[str] = field(default_factory=list[str])

    def startfile(self, path: str) -> None:
        self.started.append(path)


def test_windows_opens_a_folder_the_way_a_double_click_does(tmp_path: Path) -> None:
    shell = FakeShell()
    SystemOpener(platform="win32", run=FakeRun(), shell=shell).show_folder(tmp_path / "runs")
    assert shell.started == [str((tmp_path / "runs").resolve())]


@pytest.mark.parametrize(("platform", "command"), [("darwin", "open"), ("linux", "xdg-open")])
def test_a_mac_and_linux_open_folders_and_pages_with_their_opener(
    tmp_path: Path, platform: str, command: str
) -> None:
    run = FakeRun()
    opener = SystemOpener(platform=platform, run=run, shell=FakeShell())
    opener.show_folder(tmp_path)
    opener.open_page("x-apple.systempreferences:x")
    assert run.ran == [[command, str(tmp_path.resolve())], [command, "x-apple.systempreferences:x"]]


def test_a_relative_folder_never_reaches_the_opener_as_an_option() -> None:
    run = FakeRun()
    SystemOpener(platform="linux", run=run, shell=FakeShell()).show_folder(Path("-n"))
    assert run.ran == [["xdg-open", str(Path.cwd().resolve() / "-n")]]


@pytest.mark.parametrize(
    "run",
    [FakeRun(returncode=1), FakeRun(subprocess.TimeoutExpired(["xdg-open"], OPEN_TIMEOUT_S))],
    ids=["fails", "hangs"],
)
def test_an_opener_that_fails_says_what_it_could_not_open(tmp_path: Path, run: FakeRun) -> None:
    opener = SystemOpener(platform="darwin", run=run, shell=FakeShell())
    with pytest.raises(OSError, match="Could not open") as raised:
        opener.show_folder(tmp_path)
    assert str(tmp_path.resolve()) in str(raised.value)
