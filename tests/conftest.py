"""Every test runs against a temporary home, and the run fails if any test used it.

The default settings, documents, caches and the Hugging Face folder all point into a folder that
no test may write to; tests that need such a place use their own tmp_path.
"""

import os
import shutil
import tempfile
from collections.abc import Callable
from functools import partialmethod
from pathlib import Path

import platformdirs
import pytest
from nicegui.testing.user import User

from pyscribe.engine.process import TELEMETRY_OFF

pytest_plugins = ["pytester"]

_HOME = pytest.StashKey[Path]()
_CACHES = pytest.StashKey[Path]()
_VARIABLES = (
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "HF_HOME",
)
"""Read by the OS-specific code paths and by Hugging Face; Windows' known folders are patched."""
_FOLDERS = (
    "user_cache_path",
    "user_config_path",
    "user_data_path",
    "user_documents_path",
    "user_log_path",
    "user_state_path",
)


def _redirected(home: Path, folder: str) -> Callable[..., Path]:
    def path(appname: str | None = None, *_args: object, **_options: object) -> Path:
        return home / folder / (appname or "")

    return path


MODELS_CACHE_VARIABLE = "PYSCRIBE_TEST_MODELS_CACHE"
"""A folder for the Hugging Face downloads of the `models` tests (`nox -s models` sets it), so a
run does not fetch the models again; nothing else is redirected there."""
PAGE_CHECK_RETRIES = 50
"""NiceGUI's should_see/should_not_see retry every 0.1 s, 3 times by default. The page reads the
recordings off the event loop and redraws on its next tick, which takes longer than 0.3 s on a
busy CI runner: wait up to 5 s for the page to catch up."""


@pytest.fixture(autouse=True)
def _patient_page_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("should_see", "should_not_see"):
        check = getattr(User, name)
        monkeypatch.setattr(User, name, partialmethod(check, retries=PAGE_CHECK_RETRIES))


def _claude_guard(folder: Path) -> Path:
    """Put a `claude` that only fails first on PATH: a test must never reach the real one.

    The real command sends the transcript to Anthropic and costs money; tests pass a fake program
    to ClaudeCli instead.
    """
    folder.mkdir()
    message = "A test ran the claude command"
    (folder / "claude.cmd").write_bytes(f"@echo {message} 1>&2\r\n@exit /b 97\r\n".encode("ascii"))
    script = folder / "claude"
    script.write_bytes(f"#!/bin/sh\necho {message} >&2\nexit 97\n".encode("ascii"))
    script.chmod(0o755)
    return folder


def pytest_configure(config: pytest.Config) -> None:
    home = Path(tempfile.mkdtemp(prefix="pyscribe-unused-home-"))
    config.stash[_HOME] = home
    caches = Path(tempfile.mkdtemp(prefix="pyscribe-test-caches-"))
    config.stash[_CACHES] = caches
    # Libraries keep files of their own: the engine's a cache, libpulse (audio device tests on
    # Linux) its cookie. Point them at a test folder.
    os.environ["MPLCONFIGDIR"] = str(caches / "matplotlib")
    os.environ["PULSE_COOKIE"] = str(caches / "pulse-cookie")
    # Tests that load ONNX Runtime or pyannote themselves switch telemetry off as the engine
    # process does (test_engine_privacy.py clears these to test the engine).
    os.environ.update(TELEMETRY_OFF)
    os.environ["PATH"] = str(_claude_guard(caches / "bin")) + os.pathsep + os.environ["PATH"]
    for variable in _VARIABLES:
        os.environ[variable] = str(home / variable.lower())
    for folder in _FOLDERS:
        setattr(platformdirs, folder, _redirected(home, folder))
    if models_cache := os.environ.get(MODELS_CACHE_VARIABLE):
        os.environ["HF_HOME"] = models_cache


def pytest_sessionfinish(session: pytest.Session) -> None:
    home = session.config.stash[_HOME]
    used = sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
    shutil.rmtree(home, ignore_errors=True)
    shutil.rmtree(session.config.stash[_CACHES], ignore_errors=True)
    if used:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(
                "A test wrote into the default home instead of its tmp_path: " + ", ".join(used),
                red=True,
            )
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
