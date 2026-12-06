"""The benchmark script refuses a clip count it cannot work with, before it downloads anything."""

import sys

import bench
import pytest


@pytest.mark.parametrize("count", ["0", "-3", "many"])
def test_the_benchmark_needs_at_least_one_clip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], count: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["bench.py", "--clips", count])
    monkeypatch.setattr(bench, "clips", lambda *_args: pytest.fail("the clips were fetched"))

    with pytest.raises(SystemExit) as exited:
        bench.main()

    assert exited.value.code == 2
    assert "--clips: must be a whole number of at least 1" in capsys.readouterr().err
