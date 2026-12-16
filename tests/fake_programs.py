import os
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest


def put_on_path(
    monkeypatch: pytest.MonkeyPatch, folder: Path, programs: Mapping[str, Path]
) -> None:
    folder.mkdir(exist_ok=True)
    for name, script in programs.items():
        if os.name == "nt":
            shim = folder / f"{name}.cmd"
            shim.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            shim = folder / name
            shim.write_text(
                f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8"
            )
            shim.chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
