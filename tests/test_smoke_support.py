import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pytest
import soundfile as sf
from fastapi import FastAPI
from hang_guards import WAIT_S
from smoke_harness import Room, Transcribing, fake_outside, smoke_in
from smoke_support import free_port, launch_app, now, put_fakes_on_path, uvicorn_server


def test_the_time_of_the_smoke_test_has_a_time_zone() -> None:
    assert isinstance(now(), datetime)
    assert now().tzinfo is not None


@pytest.mark.parametrize(
    ("windows", "names"),
    [
        (True, ["claude.cmd", "codex.cmd", "pi.cmd"]),
        (False, ["claude", "codex", "pi"]),
    ],
)
def test_the_fake_summarizers_come_first_on_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, windows: bool, names: list[str]
) -> None:
    monkeypatch.setenv("PATH", "elsewhere")
    folder = tmp_path / "bin"

    put_fakes_on_path(folder, windows=windows)

    assert sorted(shim.name for shim in folder.iterdir()) == names
    assert os.environ["PATH"].split(os.pathsep) == [str(folder), "elsewhere"]
    claude = (folder / names[0]).read_text(encoding="utf-8")
    assert sys.executable in claude
    assert "fake_claude.py" in claude
    assert "fake_cli.py" in (folder / names[2]).read_text(encoding="utf-8")


def test_the_fakes_are_found_as_the_programs_they_stand_in_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", os.environ["PATH"])

    put_fakes_on_path(tmp_path / "bin")

    found = shutil.which("claude")
    assert found is not None
    assert Path(found).parent == tmp_path / "bin"


def test_a_free_port_is_a_port_number() -> None:
    assert 0 < free_port() < 2**16


def test_the_app_is_started_as_a_process_of_its_own() -> None:
    app = launch_app(["--help"])
    output = app.communicate(timeout=WAIT_S)

    assert app.returncode == 0, output


def test_the_worker_is_served_on_this_computer_only() -> None:
    server = uvicorn_server(FastAPI(), 4321)

    assert (server.config.host, server.config.port) == ("127.0.0.1", 4321)


def test_the_dialog_alternates_two_clips_with_gaps(tmp_path: Path) -> None:
    with smoke_in(tmp_path, fake_outside(tmp_path, Room(), Transcribing())) as smoke:
        dialog = smoke.dialog("de")

        audio, rate = sf.read(dialog, dtype="float32")

    assert rate == 16_000
    assert len(audio) == 4 * rate // 10 + 3 * rate // 2
