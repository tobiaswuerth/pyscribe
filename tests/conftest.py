"""Every test runs against a temporary home, and the run fails if any test used it.

The default settings, documents, caches and the Hugging Face folder all point into a folder that
no test may write to; tests that need such a place use their own tmp_path. Beyond that, a guard
refuses every file a test opens outside the temporary folders, the repository (but its folders of
real data) and the folders of Python and the system: a real data store, wherever it lies.
"""

import gc
import os
import shutil
import sys
import sysconfig
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

import platformdirs
import pytest
from hypothesis import settings

from pyscribe.engine.process import TELEMETRY_OFF

pytest_plugins = ["pytester"]
collect_ignore = ["models", "devices"]
"""Collected only when named, as `nox -s models` and `nox -s audio` do: they need downloads or
audio devices, and importing what they test (pyannote, faster-whisper) slowed every other run."""

ROOT = Path(__file__).resolve().parents[1]
_TOUCHING = frozenset(
    {"open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rmdir", "os.rename"}
    | {"shutil.rmtree"}
)
"""Audit events of opening, listing, making, removing or moving a file or folder."""
_LISTING = frozenset({"os.listdir", "os.scandir"})
_LONG = "\\\\?\\"
_LONG_UNC = _LONG + "UNC\\"
r"""Windows' prefixes for long paths, of a drive and of a share: \\?\C:\... and \\?\UNC\..."""
_REAL_DATA = ("recordings", ".bench")
"""Folders of the repository with real data, ignored by git: no test opens them."""
_FONTS = frozenset({".ttf", ".ttc", ".otf", ".fon", ".afm", ".pfb"})
"""Font files, read wherever a program installed them by libraries that draw text: no store."""
_FONT_FOLDER = "fonts"
"""A folder of fonts (macOS has /Network/Library/Fonts) and what is in it may be listed."""
_REFUSED = "store_guard_refused"
"""What a pytest-xdist worker hands its controller: the files its tests were refused."""
_LONGEST_PARAMETER = 1000
"""The longest text a test may be given as a parameter: older pytest spells it out in the
test's id, which it keeps in an environment variable, and Windows caps those at 32767
characters. A longer text is built inside the test."""


class StoreGuardError(RuntimeError):
    """Not an OSError: code that copes with a missing file must not hide the attempt."""


class _StoreGuard:
    """Refuses each file or folder a test touches outside the folders tests may use."""

    def __init__(self, allowed: Iterable[str], denied: Iterable[str]) -> None:
        self._allowed = _spellings(allowed)
        self._above = frozenset(
            os.path.normcase(str(parent))
            for folder in self._allowed
            for parent in Path(folder).parents
        )
        """The folders above those tests may use: listed (coverage learns how paths are
        spelled so), never opened."""
        self._denied = _spellings(denied)
        self.refused: list[str] = []
        self.active = True
        """An audit hook cannot be removed: it stands down once the run is over, for a process
        that goes on (mutmut runs the tests inside its own)."""

    def __call__(self, event: str, args: tuple[object, ...]) -> None:
        if self.active and event in _TOUCHING:
            for target in args[: 2 if event == "os.rename" else 1]:
                self._check(target, listing=event in _LISTING)

    def _check(self, target: object, *, listing: bool) -> None:
        if not isinstance(target, str | bytes | os.PathLike):
            return  # a file descriptor: opened before, and checked then
        path = os.fsdecode(target)
        if Path(path).suffix.lower() in _FONTS:
            return
        if listing and _FONT_FOLDER in (part.casefold() for part in Path(path).parts):
            return
        if listing and os.path.normcase(_absolute(path)) in self._above:
            return
        if self._allows(_absolute(path)) or self._allows(_absolute(str(Path(path).resolve()))):
            return
        self.refused.append(path)
        msg = f"A test opened {path}, outside its tmp_path and the repository: tests own no store."
        raise StoreGuardError(msg)

    def _allows(self, path: str) -> bool:
        spelled = os.path.normcase(path)
        return _within(spelled, self._allowed) and not _within(spelled, self._denied)


def _spellings(folders: Iterable[str]) -> tuple[str, ...]:
    """Spell each folder as given and with its links resolved, both in the platform's case."""
    return tuple(
        os.path.normcase(spelled)
        for folder in folders
        for spelled in {_absolute(folder), _absolute(str(Path(folder).resolve()))}
    )


def _absolute(path: str) -> str:
    """Return the path from the drive's root, without `..`, its links left as they are.

    Windows' prefix for long paths names the same file, so it is left out.
    """
    if path.startswith(_LONG_UNC):
        path = "\\\\" + path.removeprefix(_LONG_UNC)
    return os.path.normpath(Path(path.removeprefix(_LONG)).absolute())


def _within(path: str, folders: tuple[str, ...]) -> bool:
    return any(path == f or path.startswith(f.rstrip(os.sep) + os.sep) for f in folders)


def _folders_tests_may_use() -> set[str]:
    """Return the temporary folders, the repository, and the folders of Python and the system."""
    folders = {tempfile.gettempdir(), str(ROOT), os.devnull, sys.prefix, sys.base_prefix}
    folders.add(sys.exec_prefix)
    folders |= set(sysconfig.get_paths().values())
    if sys.platform == "win32":
        folders.add(os.environ.get("SYSTEMROOT", r"C:\Windows"))
    else:
        folders |= {"/usr", "/lib", "/lib64", "/etc", "/proc", "/sys", "/dev", "/run", "/var/lib"}
    if sys.platform == "darwin":
        folders |= {"/System", "/Library", "/private/etc"}
    if models_cache := os.environ.get(MODELS_CACHE_VARIABLE):
        folders.add(models_cache)
    return folders


_GUARD = pytest.StashKey[_StoreGuard]()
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


class _FolderPath(Protocol):
    """platformdirs' folder functions, which take the app's name and options."""

    def __call__(self, appname: str | None = None, *_args: object, **_options: object) -> Path: ...


def _redirected(home: Path, folder: str) -> _FolderPath:
    def path(appname: str | None = None, *_args: object, **_options: object) -> Path:
        return home / folder / (appname or "")

    return path


HYPOTHESIS_PROFILE_VARIABLE = "PYSCRIBE_HYPOTHESIS"
"""Names the property tests' profile: "gate" (fixed examples, the default) or "fresh"."""
settings.register_profile("gate", derandomize=True, database=None, print_blob=True)
settings.register_profile("fresh", database=None, print_blob=True, max_examples=1000)
settings.load_profile(os.environ.get(HYPOTHESIS_PROFILE_VARIABLE, "gate"))

MODELS_CACHE_VARIABLE = "PYSCRIBE_TEST_MODELS_CACHE"
"""A folder for the Hugging Face downloads of the `models` tests (`nox -s models` sets it), so a
run does not fetch the models again; nothing else is redirected there."""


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
    guard = config.stash[_GUARD] = _StoreGuard(
        _folders_tests_may_use(), [str(ROOT / name) for name in _REAL_DATA]
    )
    sys.addaudithook(guard)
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


@pytest.fixture
def pytester(pytester: pytest.Pytester) -> pytest.Pytester:
    """Give pytester's runs a configuration file of their own, so they read no other.

    Without one they take the settings of a checkout around the temporary folder (`nox -s fresh`
    puts it in one) and collect from there down; on Windows that fails when another test's
    temporary folder vanishes meanwhile.
    """
    pytester.makeini("[pytest]\n")
    return pytester


def _long_parameter(item: pytest.Item) -> bool:
    params: dict[str, object] = getattr(getattr(item, "callspec", None), "params", {})
    return any(
        isinstance(value, str | bytes) and len(value) > _LONGEST_PARAMETER
        for value in params.values()
    )


def pytest_collection_finish(session: pytest.Session) -> None:
    """Refuse parameters too long to run on Windows; leave what was collected out of GCs.

    The modules and collected tests live for the whole run, and NiceGUI's user fixture collects
    twice per test: walking them each time cost minutes per run.
    """
    if too_long := sorted(
        {item.name.split("[")[0] for item in session.items if _long_parameter(item)}
    ):
        msg = f"Build the long texts these tests are given inside them instead: {too_long}"
        raise pytest.UsageError(msg)
    gc.collect()
    gc.freeze()


def pytest_sessionfinish(session: pytest.Session) -> None:
    home = session.config.stash[_HOME]
    used = sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
    shutil.rmtree(home, ignore_errors=True)
    shutil.rmtree(session.config.stash[_CACHES], ignore_errors=True)
    if used:
        _fail_run(session, "A test wrote into the default home instead of its tmp_path: ", used)
    refused = sorted(set(session.config.stash[_GUARD].refused))
    worker_output = getattr(session.config, "workeroutput", None)  # set in xdist's workers
    if worker_output is not None:  # only the controller's report reaches the user
        worker_output[_REFUSED] = refused
    elif refused:
        _fail_run(session, "A test opened files outside its tmp_path and the repository: ", refused)


class _Worker(Protocol):
    """What this reads of a pytest-xdist worker, as its controller sees it."""

    config: pytest.Config


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: _Worker, error: object) -> None:
    """Take in the files a pytest-xdist worker's tests were refused, for the run's report."""
    del error
    output: dict[str, list[str]] = getattr(node, "workeroutput", {})  # none from a crashed one
    refused = output.get(_REFUSED, [])
    node.config.stash[_GUARD].refused.extend(refused)


def pytest_unconfigure(config: pytest.Config) -> None:
    config.stash[_GUARD].active = False


def _fail_run(session: pytest.Session, problem: str, paths: list[str]) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(problem + ", ".join(paths), red=True)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
