"""The gate: `uv run nox` runs every default session; CI runs each one as its own job.

lint, types, tests and alone share one environment (.nox/gate) with the CPU build of PyTorch;
lowest gets its own at the lowest versions the dependencies allow. highest, which CI runs weekly
and not in the gate, does the same with the newest versions (what `uv tool install` picks up) and
also runs the models session's tests, which exercise the real ML libraries; models runs them
alone, at the locked versions.
"""

import importlib
import platform
import shutil
import stat
import sys
import tomllib
import zipfile
from collections.abc import Callable
from pathlib import Path

import nox

nox.options.default_venv_backend = "none"
nox.options.error_on_missing_interpreters = True
nox.options.stop_on_first_error = True
nox.options.sessions = ["lint", "types", "tests", "alone", "lowest", "package"]

ROOT = Path(__file__).parent
GATE = ROOT / ".nox" / "gate"
LOWEST = ROOT / ".nox" / "lowest"
HIGHEST = ROOT / ".nox" / "highest"
MODELS_CACHE = ROOT / ".nox" / "models-cache"
MODELS_TESTS = ("pytest", "-m", "models", "-v", "-p", "no:cacheprovider", "tests/models")
MODELS_DOWNLOAD = ("python", "tests/models/download.py")
TELEMETRY_OFF = {"ORT_DISABLE_TELEMETRY": "1", "PYANNOTE_METRICS_ENABLED": "0"}
"""What the engine process sets (pyscribe.engine.process.TELEMETRY_OFF, a test keeps them equal),
for the sessions that load the ML libraries in their own process."""
DIST = ROOT / ".nox" / "dist"
PLATFORMS = ("win32", "darwin", "linux")
COMMANDS = ("pyscribe", "pyscribe-worker")
TWINE = "twine==6.2.0"
WSL_CLONE = "~/pyscribe-fresh"
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
PYTHON = str(PROJECT["requires-python"]).removeprefix(">=").split(",")[0]
"""The oldest supported interpreter; isolated tool runs would otherwise take the newest."""


def _in(environment: Path) -> dict[str, str]:
    return {"UV_PROJECT_ENVIRONMENT": str(environment)}


def _models_env(environment: Path) -> dict[str, str]:
    """Point the download (HF_HOME) and the tests' conftest at the models' cache, telemetry off."""
    cache = {"PYSCRIBE_TEST_MODELS_CACHE": str(MODELS_CACHE), "HF_HOME": str(MODELS_CACHE)}
    return _in(environment) | cache | TELEMETRY_OFF


def _gate(session: nox.Session, *command: str) -> None:
    """Run a command in the shared gate environment, synced to the lock file first."""
    env = _in(GATE) | {"PREK_HOME": str(ROOT / ".nox" / "prek")}
    torch_cpu = ("--no-group", "gpu", "--group", "cpu")
    session.run("uv", "run", "--locked", *torch_cpu, *command, env=env, external=True)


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
    _gate(session, "python", "-m", "tools", "stubs")


@nox.session
def stubs(session: nox.Session) -> None:
    """Check the library stubs alone: CI runs this where lint does not (some stubs are per OS)."""
    _gate(session, "python", "-m", "tools", "stubs")


@nox.session
def types(session: nox.Session) -> None:
    """Strict types, checked as on each OS, so OS-only APIs cannot slip through."""
    for target in PLATFORMS:
        _gate(session, "mypy", "--platform", target)


@nox.session
def tests(session: nox.Session) -> None:
    """Every test, with 100 % line and branch coverage."""
    _gate(session, "pytest", "--cov", *session.posargs)


@nox.session
def alone(session: nox.Session) -> None:
    """Each test file on its own, so none depends on another having run first."""
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        _gate(session, "pytest", "-q", "--no-header", str(path.relative_to(ROOT)))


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
    session.run("uv", "run", "--no-sync", "pytest", "-q", env=_in(environment), external=True)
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
        checks = importlib.import_module("tools.checks")
        if problems := checks.wheel_problems(archive.namelist()):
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
def audio(session: nox.Session) -> None:
    """Record from virtual devices (CI sets them up); see tests/devices/test_audio_devices.py."""
    _gate(session, "pytest", "-m", "audio_devices", "-v", "-p", "no:cacheprovider", "tests/devices")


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
    """Run the gate from a fresh clone of HEAD: no venv, caches or untracked files."""
    clone = Path(session.create_tmp()) / "fresh"
    _remove(clone)
    session.run("git", "clone", "--quiet", "--no-local", str(ROOT), str(clone), external=True)
    head = _said(session, "git", "rev-parse", "HEAD")
    session.run("git", "-C", str(clone), "checkout", "--quiet", "--detach", head, external=True)
    session.run("uv", "run", "--directory", str(clone), "--only-group=nox", "nox", external=True)


@nox.session(name="fresh-wsl")
def fresh_wsl(session: nox.Session) -> None:
    """Run the gate from a fresh clone in WSL, for Linux on this machine."""
    if platform.system() != "Windows":
        session.error("Run fresh-wsl on Windows; on Linux and macOS run fresh.")
    head = _said(session, "git", "rev-parse", "HEAD")
    source = _said(session, "wsl", "wslpath", "-a", ROOT.as_posix())
    script = (
        f"set -e; rm -rf {WSL_CLONE}; git clone --quiet --no-local {source} {WSL_CLONE}; "
        f"cd {WSL_CLONE}; git checkout --quiet --detach {head}; uv run --only-group=nox nox"
    )
    session.run("wsl", "-e", "bash", "-lc", script, external=True)
