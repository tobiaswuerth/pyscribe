"""Every test runs against a temporary home; a guard fails any test that opens a real data store."""

import gc
import multiprocessing
import os
import shutil
import sys
import sysconfig
import tempfile
from collections.abc import Generator, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import platformdirs
import pytest
from clock_guard import clock_reads
from disk_guard import without_the_disk
from hang_guards import running_processes, take_overdue, threads_end
from hypothesis import settings

from pyscribe.engine.process import TELEMETRY_OFF, EngineHost
from pyscribe.jobs.runners import GpuSwitch, LocalRunner

if TYPE_CHECKING:
    from jobs_harness import EngineRunners

pytest_plugins = ["pytester"]
collect_ignore = ["models", "devices"]
"""Collected only when named, as `nox -s models` and `nox -s audio` do: they need downloads or
audio devices, and importing what they test (pyannote, faster-whisper) slowed every other run."""

ROOT = Path(__file__).resolve().parents[1]
_ITS_PATH, _NEW_PATH, _BOTH_PATHS = slice(1), slice(1, 2), slice(2)
_TOUCHING = {
    "open": _ITS_PATH,
    "os.listdir": _ITS_PATH,
    "os.scandir": _ITS_PATH,
    "os.mkdir": _ITS_PATH,
    "os.remove": _ITS_PATH,
    "os.rmdir": _ITS_PATH,
    "os.chmod": _ITS_PATH,
    "os.utime": _ITS_PATH,
    "os.truncate": _ITS_PATH,
    "shutil.rmtree": _ITS_PATH,
    "os.rename": _BOTH_PATHS,
    "os.link": _BOTH_PATHS,
    "os.symlink": _NEW_PATH,
}
_LISTING = frozenset({"os.listdir", "os.scandir"})
_LONG = "\\\\?\\"
_LONG_UNC = _LONG + "UNC\\"
_REAL_DATA = ("recordings", ".bench")
_FONTS = frozenset({".ttf", ".ttc", ".otf", ".fon", ".afm", ".pfb"})
"""Font files, read wherever a program installed them by libraries that draw text: no store."""
_FONT_FOLDER = "fonts"
"""macOS keeps fonts in /Network/Library/Fonts."""
_REFUSED = "store_guard_refused"
_REAL_DEVICES = Path(__file__).parent / "devices"
"""Real audio devices deliver their blocks by the real clock."""
_LONGEST_PARAMETER = 1000
"""Older pytest spells a parameter out in the test's id, which it keeps in an environment
variable, and Windows caps those at 32767 characters."""


class StoreGuardError(RuntimeError):
    """Not an OSError: code that copes with a missing file must not hide the attempt."""


class _StoreGuard:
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
            for target in args[_TOUCHING[event]]:
                self._check(target, listing=event in _LISTING)

    def _check(self, target: object, *, listing: bool) -> None:
        if not isinstance(target, str | bytes | os.PathLike):
            return
        path = os.fsdecode(target)
        if Path(path).suffix.lower() in _FONTS:
            return
        if listing and _FONT_FOLDER in (part.casefold() for part in Path(path).parts):
            return
        if listing and os.path.normcase(_absolute(path)) in self._above:
            return
        # A link in an allowed folder can lead into a denied one: either spelling denies.
        spellings = {os.path.normcase(_absolute(p)) for p in (path, str(Path(path).resolve()))}
        if any(_within(s, self._allowed) for s in spellings) and not any(
            _within(s, self._denied) for s in spellings
        ):
            return
        self.refused.append(path)
        msg = f"A test opened {path}, outside its tmp_path and the repository: tests own no store."
        raise StoreGuardError(msg)


def _spellings(folders: Iterable[str]) -> tuple[str, ...]:
    return tuple(
        os.path.normcase(spelled)
        for folder in folders
        for spelled in {_absolute(folder), _absolute(str(Path(folder).resolve()))}
    )


def _absolute(path: str) -> str:
    """Windows' prefix for long paths names the same file, so it is left out."""
    if path.startswith(_LONG_UNC):
        path = "\\\\" + path.removeprefix(_LONG_UNC)
    return os.path.normpath(Path(path.removeprefix(_LONG)).absolute())


def _within(path: str, folders: tuple[str, ...]) -> bool:
    return any(path == f or path.startswith(f.rstrip(os.sep) + os.sep) for f in folders)


def _folders_tests_may_use() -> set[str]:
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
_OWNED_RUN_FOLDER = pytest.StashKey[Path | None]()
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
"""Read by the OS-specific code paths and by Hugging Face."""
_FOLDERS = (
    "user_cache_path",
    "user_config_path",
    "user_data_path",
    "user_documents_path",
    "user_log_path",
    "user_state_path",
)


class _FolderPath(Protocol):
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

RUN_FOLDER_VARIABLE = "PYSCRIBE_TEST_RUN_FOLDER"
"""The one temporary folder of a test run, which every process of the run puts its folders in: the
process that starts the run makes it, its xdist workers inherit it, and it goes at the end of the
run with all they left, also a worker that ended abruptly."""


def _claude_guard(folder: Path) -> Path:
    # The real `claude` sends the transcript to Anthropic and costs money: a test must never
    # reach it.
    folder.mkdir()
    message = "A test ran the claude command"
    (folder / "claude.cmd").write_bytes(f"@echo {message} 1>&2\r\n@exit /b 97\r\n".encode("ascii"))
    script = folder / "claude"
    script.write_bytes(f"#!/bin/sh\necho {message} >&2\nexit 97\n".encode("ascii"))
    script.chmod(0o755)
    return folder


@pytest.fixture(autouse=True)
def _no_real_clock_decides(request: pytest.FixtureRequest) -> Iterator[None]:
    clock_reads.clear()
    yield
    if request.path.parent == _REAL_DEVICES:
        return
    assert not clock_reads, (
        "PyScribe's code read the real clock in this test: pass it a fake clock (a FakeClock, a "
        "fixed time), or list a read that only bounds a wait in clock_guard.py: "
        f"{sorted(clock_reads)}"
    )


@pytest.fixture(autouse=True)
def _no_wait_left_overdue() -> Iterator[None]:
    take_overdue()
    yield
    overdue = take_overdue()
    assert not overdue, f"a fake waited for the test in vain: {overdue}"


@pytest.fixture(autouse=True)
def _no_thread_left_running() -> Iterator[None]:
    with threads_end():
        yield


@pytest.fixture(autouse=True)
def _nothing_left_unclosed() -> Iterator[None]:
    yield
    # Collected now, what a test left unclosed fails that test, not whichever runs when it is.
    gc.collect()


@pytest.fixture(autouse=True)
def _no_element_used_once_deleted(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    yield
    late = [
        record.stack_info
        for record in caplog.get_records("call")
        if record.name == "nicegui" and "deleted but is still being used" in record.getMessage()
    ]
    assert not late, f"stop what still uses an element when the element is deleted: {late}"


@pytest.fixture(autouse=True)
def _no_process_left_running() -> Iterator[None]:
    before = set(multiprocessing.active_children())
    yield
    left = sorted(str(child) for child in set(multiprocessing.active_children()) - before)
    assert not left, f"the test left processes running; close or end what started them: {left}"


def pytest_configure(config: pytest.Config) -> None:
    guard = config.stash[_GUARD] = _StoreGuard(
        _folders_tests_may_use(), [str(ROOT / name) for name in _REAL_DATA]
    )
    sys.addaudithook(guard)
    os.fsync = without_the_disk
    run = _run_folder(config)
    # What the code leaves in the temporary folder goes with the run; pytest keeps its own there.
    os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", tempfile.gettempdir())
    tempfile.tempdir = tempfile.mkdtemp(prefix="pyscribe-test-temp-", dir=run)
    home = Path(tempfile.mkdtemp(prefix="pyscribe-unused-home-", dir=run))
    config.stash[_HOME] = home
    caches = Path(tempfile.mkdtemp(prefix="pyscribe-test-caches-", dir=run))
    # Libraries keep files of their own: the engine's a cache, libpulse (audio device tests on
    # Linux) its cookie.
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
def engine_runners() -> Iterator["EngineRunners"]:
    hosts: list[EngineHost] = []

    def runner(target: str, *, gpu: GpuSwitch | None = None) -> LocalRunner:
        hosts.append(EngineHost(f"engine_targets:{target}"))
        return LocalRunner(hosts[-1], gpu=gpu)

    yield runner
    for host in hosts:
        host.close()


@pytest.fixture
def pytester(pytester: pytest.Pytester) -> pytest.Pytester:
    # Without a configuration file of their own, pytester's runs take the settings of a checkout
    # around the temporary folder (`nox -s fresh` puts it in one) and collect from there down; on
    # Windows that fails when another test's temporary folder vanishes meanwhile.
    pytester.makeini("[pytest]\n")
    return pytester


def _long_parameter(item: pytest.Item) -> bool:
    params: dict[str, object] = getattr(getattr(item, "callspec", None), "params", {})
    return any(
        isinstance(value, str | bytes) and len(value) > _LONGEST_PARAMETER
        for value in params.values()
    )


def pytest_collection_finish(session: pytest.Session) -> None:
    # The modules and collected tests live for the whole run, and NiceGUI's user fixture collects
    # twice per test: walking them each time cost minutes per run.
    if too_long := sorted(
        {item.name.split("[")[0] for item in session.items if _long_parameter(item)}
    ):
        msg = f"Build the long texts these tests are given inside them instead: {too_long}"
        raise pytest.UsageError(msg)
    gc.collect()
    gc.freeze()


def _run_folder(config: pytest.Config) -> Path:
    if inherited := os.environ.get(RUN_FOLDER_VARIABLE):
        config.stash[_OWNED_RUN_FOLDER] = None
        return Path(inherited)
    folder = Path(tempfile.mkdtemp(prefix="pyscribe-test-run-"))
    os.environ[RUN_FOLDER_VARIABLE] = str(folder)
    config.stash[_OWNED_RUN_FOLDER] = folder
    return folder


@pytest.hookimpl(wrapper=True)
def pytest_sessionfinish(session: pytest.Session) -> Iterator[None]:
    # The tests are over: pytest's own clean-up of earlier runs follows, and on POSIX it removes
    # entries by names relative to a folder, which the guard would take for the repository's.
    session.config.stash[_GUARD].active = False
    yield  # after xdist ended its workers, whose folders are in the run's
    home = session.config.stash[_HOME]
    used = sorted(str(p.relative_to(home)) for p in home.rglob("*") if p.is_file())
    if used:
        _fail_run(session, "A test wrote into the default home instead of its tmp_path: ", used)
    if (run := session.config.stash[_OWNED_RUN_FOLDER]) is not None:
        try:
            shutil.rmtree(run)
        except OSError as error:
            problem = "The test run could not remove its temporary folder; a test left it held: "
            _fail_run(session, problem, [f"{error}\n{running_processes()}"])
    refused = sorted(set(session.config.stash[_GUARD].refused))
    worker_output = getattr(session.config, "workeroutput", None)  # set in xdist's workers
    if worker_output is not None:  # only the controller's report reaches the user
        worker_output[_REFUSED] = refused
    elif refused:
        _fail_run(session, "A test opened files outside its tmp_path and the repository: ", refused)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    del item
    report = yield
    if report.failed:
        # A process that outlived its test, or that holds what the test waits for, is named here.
        report.sections.append(("processes when it failed", running_processes()))
    return report


class _Worker(Protocol):
    config: pytest.Config


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: _Worker, error: object) -> None:
    del error
    output: dict[str, list[str]] = getattr(node, "workeroutput", {})  # none from a crashed one
    refused = output.get(_REFUSED, [])
    node.config.stash[_GUARD].refused.extend(refused)


def _fail_run(session: pytest.Session, problem: str, paths: list[str]) -> None:
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if reporter is not None:
        reporter.write_line(problem + ", ".join(paths), red=True)
    session.exitstatus = pytest.ExitCode.TESTS_FAILED
