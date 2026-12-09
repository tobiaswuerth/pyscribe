"""The gate: `uv run nox` before a commit, `uv run nox -s push` (the git hook) before a push.

The gate runs every default session; CI runs each as its own job. push runs the gate and lowest
from fresh clones of HEAD.

lint, types, tests and alone share one environment (.nox/gate) with the CPU build of PyTorch;
lowest gets its own at the lowest versions the dependencies allow. highest, which CI runs weekly
and not in the gate, does the same with the newest versions (what `uv tool install` picks up) and
also runs the models session's tests, which exercise the real ML libraries; models runs them
alone, at the locked versions.
"""

import importlib
import os
import platform
import shutil
import stat
import sys
import tomllib
import zipfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import nox
from nox.command import CommandFailed

nox.options.default_venv_backend = "none"
nox.options.error_on_missing_interpreters = True
nox.options.stop_on_first_error = True
nox.options.sessions = ["lint", "types", "tests", "alone", "package"]

ROOT = Path(__file__).parent
GATE = ROOT / ".nox" / "gate"
LOWEST = ROOT / ".nox" / "lowest"
HIGHEST = ROOT / ".nox" / "highest"
MODELS_CACHE = ROOT / ".nox" / "models-cache"
MODELS_TESTS = ("pytest", "-v", "-p", "no:cacheprovider", "tests/models")
MODELS_DOWNLOAD = ("python", "tests/models/download.py")
TELEMETRY_OFF = {"ORT_DISABLE_TELEMETRY": "1", "PYANNOTE_METRICS_ENABLED": "0"}
"""What the engine process sets (pyscribe.engine.process.TELEMETRY_OFF, a test keeps them equal),
for the sessions that load the ML libraries in their own process."""
DIST = ROOT / ".nox" / "dist"
PLATFORMS = ("win32", "darwin", "linux")
COMMANDS = ("pyscribe", "pyscribe-worker")
TWINE = "twine==6.2.0"
WSL_CLONE = "~/pyscribe-fresh"
WSL_MUTANTS = "~/pyscribe-mutants"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
PYTHON = str(PROJECT["requires-python"]).removeprefix(">=").split(",")[0]
"""The oldest supported interpreter; isolated tool runs would otherwise take the newest."""
MOST_WORKERS = 8
WORKERS = min(MOST_WORKERS, os.cpu_count() or 1)
"""Test processes side by side: enough to be quick, few enough to leave the machine usable."""
PARALLEL = ("-n", str(WORKERS), "--dist=worksteal")
"""pytest-xdist's options; worksteal evens out files of very different lengths."""
ALONE = ("pytest", "-q", "--no-header", "-p", "no:cacheprovider")
"""One test file's run; without the cache, runs side by side do not write the same files."""
ALONE_TMP = ROOT / ".nox" / "alone"
"""Each file's run gets a temporary folder of its own here: runs side by side that share
pytest's default one delete each other's old folders and fail on Windows."""
FRESH_SESSIONS = (*nox.options.sessions, "lowest")
"""What a fresh clone runs: the gate, and the tests at the version floors."""
NON_TEST_CODE = (
    "src",
    "tools",
    "scripts",
    "hardware",
    "noxfile.py",
    "tests/vulture_whitelist_framework.py",
)
"""What the second vulture run reads: a name only the tests use is dead code there."""
PUSH_CHECKS = ("fresh", *(("fresh-wsl",) if platform.system() == "Windows" else ()))
"""What must pass before a push: a fresh clone of HEAD on each OS this machine runs."""


def _in(environment: Path) -> dict[str, str]:
    return {"UV_PROJECT_ENVIRONMENT": str(environment)}


def _models_env(environment: Path) -> dict[str, str]:
    """Point the download (HF_HOME) and the tests' conftest at the models' cache, telemetry off."""
    cache = {"PYSCRIBE_TEST_MODELS_CACHE": str(MODELS_CACHE), "HF_HOME": str(MODELS_CACHE)}
    return _in(environment) | cache | TELEMETRY_OFF


def _gate_env() -> dict[str, str]:
    return _in(GATE) | {"PREK_HOME": str(ROOT / ".nox" / "prek")}


def _gate(session: nox.Session, *command: str) -> None:
    """Run a command in the shared gate environment, synced to the lock file first."""
    torch_cpu = ("--no-group", "gpu", "--group", "cpu")
    session.run("uv", "run", "--locked", *torch_cpu, *command, env=_gate_env(), external=True)


def _remove(tree: Path) -> None:
    """Delete a folder if it exists, including the read-only files git writes on Windows."""

    def writable_then_retry(remove: Callable[[str], object], path: str, _error: object) -> None:
        Path(path).chmod(stat.S_IWRITE)
        remove(path)

    if tree.exists():
        shutil.rmtree(tree, onexc=writable_then_retry)


def _said(session: nox.Session, *command: str) -> str:
    output = session.run(*command, external=True, silent=True)
    return output.strip() if isinstance(output, str) else ""


@nox.session
def lint(session: nox.Session) -> None:
    """Hooks over every file, architecture rules, dead code and the hand-written library stubs."""
    if untracked := _said(session, "git", "ls-files", "--others", "--exclude-standard"):
        session.error(f"Track or ignore these; the hooks check tracked files only:\n{untracked}")
    _gate(session, "prek", "run", "--all-files", "--show-diff-on-failure")
    _gate(session, "lint-imports")
    _gate(session, "vulture")
    _gate(session, "vulture", *NON_TEST_CODE)
    _gate(session, "python", "-m", "tools", "stubs")


@nox.session
def types(session: nox.Session) -> None:
    """Strict types, checked as on each OS, so OS-only APIs cannot slip through.

    Each OS has its own cache: one shared cache is thrown away whenever the OS changes.
    """
    checks = {
        target: ("mypy", "--platform", target, f"--cache-dir=.mypy_cache/{target}")
        for target in PLATFORMS
    }
    if failing := _side_by_side(session, checks):
        session.error(f"Types do not check as on {', '.join(failing)}")


@nox.session
def tests(session: nox.Session) -> None:
    """Every test, in several processes, with 100 % line and branch coverage."""
    _gate(session, "pytest", "--cov", *PARALLEL, *session.posargs)


@nox.session
def properties(session: nox.Session) -> None:
    """Run the property tests with fresh random examples, many of them: once before a release.

    The gate draws the same examples every time, so that a failure reproduces; this run looks
    further. A failure prints the blob that reproduces it.
    """
    files = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "tests").glob("test_*.py"))
        if "@given" in path.read_text(encoding="utf-8")
    ]
    env = _gate_env() | {"PYSCRIBE_HYPOTHESIS": "fresh"}
    torch_cpu = ("--no-group", "gpu", "--group", "cpu")
    session.run(
        "uv", "run", "--locked", *torch_cpu, *ALONE, *PARALLEL, *files, env=env, external=True
    )


@nox.session
def alone(session: nox.Session) -> None:
    """Each test file in its own process, so none depends on another having run first."""
    paths = [str(path.relative_to(ROOT)) for path in sorted((ROOT / "tests").glob("test_*.py"))]
    ALONE_TMP.mkdir(parents=True, exist_ok=True)  # pytest makes each run's folder, not its parent
    runs = {path: (*ALONE, f"--basetemp={ALONE_TMP / Path(path).stem}", path) for path in paths}
    if failing := _side_by_side(session, runs):
        session.error(f"These test files fail on their own: {', '.join(failing)}")


def _side_by_side(session: nox.Session, commands: Mapping[str, Sequence[str]]) -> list[str]:
    """Run the commands at once in the gate environment, synced first; name those that failed.

    nox shows the output of each that failed.
    """
    _gate(session, "python", "--version")

    def passes(command: Sequence[str]) -> bool:
        try:
            session.run(
                "uv", "run", "--no-sync", *command, env=_gate_env(), external=True, silent=True
            )
        except CommandFailed:
            return False
        return True

    with ThreadPoolExecutor(WORKERS) as pool:
        passed = list(pool.map(passes, commands.values()))
    return [name for name, ok in zip(commands, passed, strict=True) if not ok]


def _test_resolved(
    session: nox.Session, environment: Path, resolution: str, *, models: bool = False
) -> None:
    """Install PyScribe and its tests' tools in a new environment, resolved as asked, and test."""
    _remove(environment)
    session.run("uv", "venv", "--quiet", str(environment), external=True)
    session.run(
        "uv",
        "pip",
        "install",
        "--quiet",
        f"--python={environment}",
        f"--resolution={resolution}",
        "--torch-backend=cpu",
        "--group=dev",
        "--editable",
        ".",
        external=True,
    )
    session.run(
        "uv", "run", "--no-sync", "pytest", "-q", *PARALLEL, env=_in(environment), external=True
    )
    if models:
        for command in (MODELS_DOWNLOAD, MODELS_TESTS):
            session.run(
                "uv", "run", "--no-sync", *command, env=_models_env(environment), external=True
            )


@nox.session
def lowest(session: nox.Session) -> None:
    """Run the tests at the lowest versions the dependency bounds allow."""
    _test_resolved(session, LOWEST, "lowest-direct")


@nox.session
def highest(session: nox.Session) -> None:
    """Run the tests, and the real models, at the newest versions the bounds allow (not uv.lock)."""
    _test_resolved(session, HIGHEST, "highest", models=True)


@nox.session
def models(session: nox.Session) -> None:
    """Run the model adapters on CPU against the real ML libraries (downloads about 0.8 GB)."""
    torch_cpu = ("--no-group", "gpu", "--group", "cpu")
    for command in (MODELS_DOWNLOAD, MODELS_TESTS):
        session.run(
            "uv", "run", "--locked", *torch_cpu, *command, env=_models_env(GATE), external=True
        )


@nox.session
def package(session: nox.Session) -> None:
    """Build what a release publishes, check it, and start both commands from the wheel."""
    _remove(DIST)
    session.run("uv", "build", "--no-sources", f"--out-dir={DIST}", external=True)
    (wheel,) = DIST.glob("*.whl")
    (sdist,) = DIST.glob("*.tar.gz")
    session.run("uvx", TWINE, "check", "--strict", str(wheel), str(sdist), external=True)
    with zipfile.ZipFile(wheel) as archive:
        # nox loads this file by path, so the repository's own package is imported from ROOT.
        sys.path.insert(0, str(ROOT))
        contents = importlib.import_module("tools.wheel")
        if problems := contents.wheel_problems(archive.namelist()):
            session.error("\n".join(problems))
    version = _said(session, "uv", "version", "--short")
    for command in COMMANDS:
        reported = _said(
            session,
            "uv",
            "tool",
            "run",
            "--quiet",
            "--isolated",
            f"--python={PYTHON}",
            "--torch-backend=cpu",
            f"--from={wheel}",
            command,
            "--version",
        )
        if reported != f"{command} {version}":
            session.error(f"{command} --version said {reported!r}, expected '{command} {version}'.")


@nox.session
def audit(session: nox.Session) -> None:
    """Look up known advisories of the locked, the lowest and the newest allowed versions.

    CI runs it weekly: advisories appear without any change here. Each resolution is locked in a
    temporary copy of the project, so uv.lock stays as it is.
    """
    quiet = ("--preview-features", "audit-command")
    session.run("uv", "audit", "--locked", *quiet, external=True)
    for name, resolution in (
        ("lowest", ("--resolution", "lowest-direct")),
        ("newest", ("--upgrade",)),
    ):
        copy = Path(session.create_tmp()) / f"audit-{name}"
        _remove(copy)
        copy.mkdir(parents=True)
        for file in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(ROOT / file, copy / file)
        session.run("uv", "lock", "--quiet", f"--directory={copy}", *resolution, external=True)
        session.run("uv", "audit", "--frozen", f"--directory={copy}", *quiet, external=True)


@nox.session
def audio(session: nox.Session) -> None:
    """Record from virtual devices (CI sets them up); see tests/devices/test_audio_devices.py."""
    _gate(session, "pytest", "-v", "-p", "no:cacheprovider", "tests/devices")


@nox.session
def smoke(session: nox.Session) -> None:
    """End to end with real devices, models, GPU and CPU; arguments go to hardware/smoke.py."""
    session.run(
        "uv",
        "run",
        "--locked",
        "python",
        "hardware/smoke.py",
        *session.posargs,
        env=_in(ROOT / ".nox" / "smoke") | TELEMETRY_OFF,
        external=True,
    )


@nox.session
def bench(session: nox.Session) -> None:
    """Word error rate and speed of the model presets; arguments go to hardware/bench.py."""
    session.run(
        "uv",
        "run",
        "--locked",
        "python",
        "hardware/bench.py",
        *session.posargs,
        env=_in(ROOT / ".nox" / "smoke") | TELEMETRY_OFF,
        external=True,
    )


@nox.session
def fresh(session: nox.Session) -> None:
    """Run the gate and lowest from a fresh clone of HEAD: no venv, caches or untracked files."""
    head = _said(session, "git", "rev-parse", "HEAD")
    clone = Path(session.create_tmp()) / "fresh"
    _remove(clone)
    session.run("git", "clone", "--quiet", "--no-local", str(ROOT), str(clone), external=True)
    session.run("git", "-C", str(clone), "checkout", "--quiet", "--detach", head, external=True)
    nox_in_clone = ("uv", "run", "--directory", str(clone), "--only-group=nox", "nox")
    session.run(*nox_in_clone, "-s", *FRESH_SESSIONS, external=True)


@nox.session(name="fresh-wsl")
def fresh_wsl(session: nox.Session) -> None:
    """Run the gate and lowest from a fresh clone in WSL, for Linux on this machine."""
    if platform.system() != "Windows":
        session.error("Run fresh-wsl on Windows; on Linux and macOS run fresh.")
    head = _said(session, "git", "rev-parse", "HEAD")
    source = _said(session, "wsl", "wslpath", "-a", ROOT.as_posix())
    script = (
        f"set -e; rm -rf {WSL_CLONE}; git clone --quiet --no-local {source} {WSL_CLONE}; "
        f"cd {WSL_CLONE}; git checkout --quiet --detach {head}; "
        f"uv run --only-group=nox nox -s {' '.join(FRESH_SESSIONS)}"
    )
    session.run("wsl", "-e", "bash", "-lc", script, external=True)


@nox.session
def mutants(session: nox.Session) -> None:
    """Mutation tests of the functions named, e.g. `-- "pyscribe.domain.search*"` (mutmut)."""
    if platform.system() != "Windows":
        _gate(session, "mutmut", "run", *session.posargs)
        return
    source = _said(session, "wsl", "wslpath", "-a", ROOT.as_posix())  # mutmut needs POSIX
    script = (
        f"set -e; rm -rf {WSL_MUTANTS}; mkdir {WSL_MUTANTS}; cd {source}; "
        f"git ls-files -coz --exclude-standard | rsync -a0 --ignore-missing-args --files-from=- . "
        f"{WSL_MUTANTS}; "
        f'cd {WSL_MUTANTS}; uv run --locked --no-group gpu --group cpu mutmut run "$@"'
    )
    session.run("wsl", "-e", "bash", "-lc", script, "mutants", *session.posargs, external=True)


@nox.session
def push(session: nox.Session) -> None:
    """Run what must pass before a push, side by side; each check writes .nox/push-<name>.log."""
    with ThreadPoolExecutor(len(PUSH_CHECKS)) as pool:
        passed = list(pool.map(partial(_check_passes, session, logs=ROOT / ".nox"), PUSH_CHECKS))
    if failing := [name for name, ok in zip(PUSH_CHECKS, passed, strict=True) if not ok]:
        logs = ", ".join(f".nox/push-{name}.log" for name in failing)
        session.error(f"{', '.join(failing)} failed; see {logs}")


def _check_passes(session: nox.Session, name: str, logs: Path) -> bool:
    """Run one nox session in its own nox process, its output into its log in `logs`."""
    logs.mkdir(parents=True, exist_ok=True)  # a fresh clone has none
    with (logs / f"push-{name}.log").open("w", encoding="utf-8") as log:
        try:
            session.run(sys.executable, "-m", "nox", "-s", name, stdout=log, external=True)
        except CommandFailed:
            return False
    return True
