import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import bench
import pytest
import smoke
from smoke import STEPS, main, removal_failure
from smoke_harness import Room, Transcribing, fake_outside
from smoke_support import Outside, Smoke


def outside_for(tmp_path: Path) -> Outside:
    return fake_outside(tmp_path, Room(), Transcribing())


def steps(ran: list[str], *, failing: str = "") -> dict[str, tuple[str, Callable[[Smoke], None]]]:
    def step(name: str) -> Callable[[Smoke], None]:
        def run(smoke: Smoke) -> None:
            assert smoke.root.is_dir()
            ran.append(name)
            if name == failing:
                msg = "heard nothing"
                raise AssertionError(msg)

        return run

    return {name: (f"the {name} step", step(name)) for name in ("first", "second", "third")}


def test_every_step_runs_and_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ran: list[str] = []

    main([], steps=steps(ran), outside=outside_for(tmp_path))

    assert ran == ["first", "second", "third"]
    out = capsys.readouterr().out
    assert "PASS  first" in out
    assert "All smoke steps passed." in out


def test_a_failing_step_is_reported_and_the_others_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    ran: list[str] = []

    with pytest.raises(SystemExit) as exited:
        main([], steps=steps(ran, failing="second"), outside=outside_for(tmp_path))

    assert exited.value.code == 1
    assert ran == ["first", "second", "third"]
    out = capsys.readouterr().out
    assert "FAIL  second" in out
    assert "Failed steps: second" in out
    assert "All smoke steps passed." not in out
    assert "heard nothing" in caplog.text


def test_a_skipped_step_does_not_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ran: list[str] = []

    main(["--skip", "first", "third"], steps=steps(ran), outside=outside_for(tmp_path))

    assert ran == ["second"]
    assert "SKIP  first" in capsys.readouterr().out


def test_a_folder_left_behind_fails_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def remove(root: Path) -> str:
        assert removal_failure(root) is None
        return f"could not remove {root}: in use"

    with pytest.raises(SystemExit) as exited:
        main([], steps=steps([]), outside=outside_for(tmp_path), remove=remove)

    assert exited.value.code == 1
    out = capsys.readouterr().out
    assert "FAIL  cleanup   could not remove" in out
    assert "Failed steps: cleanup" in out


def test_the_smoke_test_offers_every_step_to_skip(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["--help"])

    assert exited.value.code == 0
    assert ",".join(STEPS) in "".join(capsys.readouterr().out.split())


@pytest.mark.parametrize("script", [smoke, bench], ids=["smoke", "bench"])
def test_a_script_run_by_its_path_reads_its_command_line(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert script.__file__
    path = Path(script.__file__)
    monkeypatch.setattr(sys, "argv", [str(path), "--help"])

    with pytest.raises(SystemExit) as exited:
        runpy.run_path(str(path), run_name="__main__")

    assert exited.value.code == 0
    assert f"nox -s {path.stem}" in capsys.readouterr().out
