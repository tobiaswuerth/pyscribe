import importlib
import io
import os
import stat
import tarfile
import threading
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import IO, NoReturn, cast

import nox
import pytest
from nox.command import CommandFailed
from repo_files import ROOT

type Command = tuple[str, ...]


class SessionError(Exception):
    pass


@dataclass
class FakeSession:
    """Runs nothing: it notes each command and answers as the test tells it."""

    tmp: Path
    said: Callable[[Command], str | None] = lambda _command: None
    fails: Callable[[Command], bool] = lambda _command: False
    made: Callable[[Command], None] = lambda _command: None
    posargs: list[str] = field(default_factory=list)
    ran: list[Command] = field(default_factory=list)
    envs: dict[Command, dict[str, str]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def run(
        self,
        *args: str,
        env: dict[str, str] | None = None,
        stdout: IO[str] | None = None,
        **_options: object,
    ) -> str | None:
        command = tuple(str(arg) for arg in args)
        with self._lock:
            self.ran.append(command)
            self.envs[command] = env or {}
        if stdout is not None:
            stdout.write("ran\n")
        if self.fails(command):
            raise CommandFailed
        self.made(command)
        return self.said(command)

    def error(self, *args: object) -> NoReturn:
        raise SessionError(" ".join(str(arg) for arg in args))

    def create_tmp(self) -> str:
        self.tmp.mkdir(parents=True, exist_ok=True)
        return str(self.tmp)


@pytest.fixture
def noxfile() -> ModuleType:
    return importlib.import_module("noxfile")


def _run(session: Callable[[nox.Session], None], fake: FakeSession) -> list[Command]:
    session(cast("nox.Session", fake))
    return fake.ran


def _with(fake: FakeSession, *words: str) -> list[Command]:
    return [command for command in fake.ran if all(word in command for word in words)]


def test_lint_runs_the_hooks_and_every_check_of_the_code(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    ran = _run(noxfile.lint, FakeSession(tmp_path))

    assert [command[7:] for command in ran[1:]] == [
        ("prek", "run", "--all-files", "--show-diff-on-failure"),
        ("lint-imports",),
        ("vulture",),
        ("vulture", *noxfile.NON_TEST_CODE),
        ("python", "-m", "tools", "stubs"),
    ]


def test_lint_refuses_files_that_are_neither_tracked_nor_ignored(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path, said=lambda command: "notes.txt" if "ls-files" in command else "")

    with pytest.raises(SessionError, match=r"Track or ignore these.*\n?notes\.txt"):
        _run(noxfile.lint, fake)


def test_types_are_checked_as_on_each_platform_and_a_failure_names_it(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path, fails=lambda command: "darwin" in command)

    with pytest.raises(SessionError, match="Types do not check as on darwin"):
        _run(noxfile.types, fake)

    platforms = {command[command.index("--platform") + 1] for command in _with(fake, "mypy")}
    assert platforms == {"win32", "darwin", "linux"}


@pytest.mark.parametrize(("session", "runs"), [("types", 3), ("alone", None)])
def test_checks_side_by_side_that_all_pass_each_run_once_and_pass_the_session(
    noxfile: ModuleType, tmp_path: Path, session: str, runs: int | None
) -> None:
    ran = _run(getattr(noxfile, session), FakeSession(tmp_path))

    assert sum("--no-sync" in c for c in ran) == (runs or len([*ROOT.glob("tests/test_*.py")]))


def test_the_tests_run_with_coverage_and_what_was_passed(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    ran = _run(noxfile.tests, FakeSession(tmp_path, posargs=["-k", "cuts"]))

    gate = ("uv", "run", "--locked", "--no-group", "gpu", "--group", "cpu")
    assert ran == [(*gate, "pytest", "--cov", *noxfile.PARALLEL, "-k", "cuts")]


def test_the_property_tests_run_with_fresh_examples_and_nothing_else(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path)

    [command] = _run(noxfile.properties, fake)

    files = {part for part in command if part.startswith("tests")}
    with_properties = {
        f"tests/{path.name}"
        for path in (ROOT / "tests").glob("test_*.py")
        if "@given" in path.read_text(encoding="utf-8")
    }
    assert {Path(file).as_posix() for file in files} == with_properties
    assert fake.envs[command]["PYSCRIBE_HYPOTHESIS"] == "fresh"


def test_each_test_file_runs_alone_in_a_folder_of_its_own(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path, fails=lambda command: command[-1].endswith("test_cuts.py"))

    with pytest.raises(SessionError, match=r"fail on their own: tests.test_cuts\.py$"):
        _run(noxfile.alone, fake)

    runs = _with(fake, "--no-sync")
    folders = {next(part for part in run if part.startswith("--basetemp=")) for run in runs}
    assert len(runs) == len(folders) == len(list((ROOT / "tests").glob("test_*.py")))
    assert all(folder.startswith(f"--basetemp={tmp_path}") for folder in folders)


@pytest.mark.parametrize(
    ("session", "resolution", "models"),
    [("lowest", "lowest-direct", False), ("highest", "highest", True)],
)
def test_the_lowest_and_newest_versions_get_a_fresh_environment(
    noxfile: ModuleType, tmp_path: Path, session: str, resolution: str, *, models: bool
) -> None:
    fake = FakeSession(tmp_path)

    ran = _run(getattr(noxfile, session), fake)

    environment = str(getattr(noxfile, session.upper()))
    assert ran[0] == ("uv", "venv", "--clear", "--quiet", environment)
    assert f"--resolution={resolution}" in ran[1]
    assert bool(_with(fake, *noxfile.MODELS_TESTS)) == models
    assert all(fake.envs[command]["UV_PROJECT_ENVIRONMENT"] == environment for command in ran[2:])


def test_the_models_are_downloaded_then_tested_without_telemetry(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path)

    ran = _run(noxfile.models, fake)

    assert [command[7:] for command in ran] == [noxfile.MODELS_DOWNLOAD, noxfile.MODELS_TESTS]
    assert all(fake.envs[command]["HF_HOME"] == str(noxfile.MODELS_CACHE) for command in ran)
    assert all(noxfile.TELEMETRY_OFF.items() <= fake.envs[command].items() for command in ran)


@pytest.mark.parametrize(
    ("session", "script"),
    [("audio", "tests/devices"), ("smoke", "hardware/smoke.py"), ("bench", "hardware/bench.py")],
)
def test_the_sessions_for_real_devices_run_their_one_command(
    noxfile: ModuleType, tmp_path: Path, session: str, script: str
) -> None:
    fake = FakeSession(tmp_path, posargs=["--skip", "gpu"])

    [command] = _run(getattr(noxfile, session), fake)

    assert script in command
    on_hardware = session != "audio"
    assert (command[-2:] == ("--skip", "gpu")) == on_hardware
    assert (noxfile.TELEMETRY_OFF.items() <= fake.envs[command].items()) == on_hardware


def _built(dist_files: dict[str, list[str]]) -> Callable[[Command], None]:
    def build(command: Command) -> None:
        if command[:2] != ("uv", "build"):
            return
        out = Path(command[-1].removeprefix("--out-dir="))
        out.mkdir(parents=True)
        with zipfile.ZipFile(out / "p.whl", "w") as archive:
            for name in dist_files["wheel"]:
                archive.writestr(name, "")
        with tarfile.open(out / "p.tar.gz", "w:gz") as archive:
            for name in dist_files["sdist"]:
                archive.addfile(tarfile.TarInfo(name), io.BytesIO(b""))

    return build


_GOOD_WHEEL = [
    "pyscribe/py.typed",
    "pyscribe/ui/theme.css",
    "pyscribe/ui/assets/pyscribe.ico",
    "pyscribe/ui/assets/pyscribe.png",
]


def _answers(version: str) -> Callable[[Command], str | None]:
    def said(command: Command) -> str | None:
        if command[:2] == ("git", "ls-files"):
            return "pyproject.toml"
        if command[:2] == ("uv", "version"):
            return "3.2.0"
        if command[:3] == ("uv", "tool", "run"):
            return f"{command[-2]} {version}"
        return None

    return said


def test_the_package_is_built_checked_and_started_from_its_wheel(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "dist").mkdir(parents=True)
    (tmp_path / "dist" / "old.whl").write_bytes(b"")
    dist = {"wheel": _GOOD_WHEEL, "sdist": ["p-1/PKG-INFO", "p-1/pyproject.toml"]}
    fake = FakeSession(tmp_path, said=_answers("3.2.0"), made=_built(dist))

    _run(noxfile.package, fake)

    started = _with(fake, "tool", "--version")
    assert [command[-2] for command in started] == list(noxfile.COMMANDS)
    assert all(f"--from={tmp_path / 'dist' / 'p.whl'}" in command for command in started)


def test_a_package_with_stray_files_is_refused(noxfile: ModuleType, tmp_path: Path) -> None:
    dist = {"wheel": [*_GOOD_WHEEL, "notes.txt"], "sdist": ["p-1/PKG-INFO"]}
    fake = FakeSession(tmp_path, said=_answers("3.2.0"), made=_built(dist))

    with pytest.raises(SessionError, match=r"outside the package: \['notes.txt'\]"):
        _run(noxfile.package, fake)


def test_a_command_of_the_package_that_names_another_version_is_refused(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    dist = {"wheel": _GOOD_WHEEL, "sdist": ["p-1/PKG-INFO"]}
    fake = FakeSession(tmp_path, said=_answers("3.1.0"), made=_built(dist))

    with pytest.raises(SessionError, match=r"pyscribe --version said 'pyscribe 3\.1\.0'"):
        _run(noxfile.package, fake)


def test_advisories_are_looked_up_for_the_locked_the_lowest_and_the_newest_versions(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "audit-lowest").mkdir()
    fake = FakeSession(tmp_path)

    _run(noxfile.audit, fake)

    copies = [tmp_path / "audit-lowest", tmp_path / "audit-newest"]
    assert [[part for part in audit if "directory" in part] for audit in _with(fake, "audit")] == [
        [],
        *([f"--directory={copy}"] for copy in copies),
    ]
    for name, resolution in (("lowest", "lowest-direct"), ("newest", "--upgrade")):
        copy = tmp_path / f"audit-{name}"
        assert sorted(path.name for path in copy.iterdir()) == [
            "LICENSE",
            "README.md",
            "pyproject.toml",
        ]
        [lock] = _with(fake, "lock", f"--directory={copy}")
        assert resolution in lock


def test_fresh_runs_the_gate_in_a_clone_of_head(noxfile: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "fresh").mkdir()
    (tmp_path / "fresh" / "left.txt").write_text("from the last run", encoding="utf-8")
    fake = FakeSession(tmp_path, said=lambda command: "abc123" if "rev-parse" in command else "")

    ran = _run(noxfile.fresh, fake)

    clone = str(tmp_path / "fresh")
    assert ("git", "-C", clone, "checkout", "--quiet", "--detach", "abc123") in ran
    assert ran[-1][-len(noxfile.FRESH_SESSIONS) - 1 :] == ("-s", *noxfile.FRESH_SESSIONS)
    assert not (tmp_path / "fresh" / "left.txt").exists()


def _wsl_paths(command: Command) -> str:
    return "/mnt/d/pyscribe" if "wslpath" in command else "D:/pyscribe/.git"


def test_fresh_wsl_clones_into_wsl_on_windows_and_refuses_elsewhere(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    on_windows = FakeSession(tmp_path, said=_wsl_paths)
    noxfile._fresh_wsl(cast("nox.Session", on_windows), windows=True)
    elsewhere = FakeSession(tmp_path)

    with pytest.raises(SessionError, match="Run fresh-wsl on Windows"):
        noxfile._fresh_wsl(cast("nox.Session", elsewhere), windows=False)

    [clone] = _with(on_windows, "wsl", "-lc")
    assert "git clone --quiet --no-local /mnt/d/pyscribe" in clone[-1]


def test_mutants_run_in_wsl_on_windows_and_here_elsewhere(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    on_windows = FakeSession(tmp_path, said=_wsl_paths, posargs=["pyscribe.domain.cuts*"])
    noxfile._mutants(cast("nox.Session", on_windows), windows=True)
    elsewhere = FakeSession(tmp_path, posargs=["pyscribe.domain.cuts*"])
    noxfile._mutants(cast("nox.Session", elsewhere), windows=False)

    [in_wsl] = _with(on_windows, "-lc")
    assert in_wsl[-2:] == ("mutants", "pyscribe.domain.cuts*")
    assert "cd /mnt/d/pyscribe;" in in_wsl[4]
    assert elsewhere.ran[0][-3:] == ("mutmut", "run", "pyscribe.domain.cuts*")


@pytest.mark.parametrize("session", ["fresh_wsl", "mutants"])
def test_the_platform_sessions_go_by_this_machine(
    noxfile: ModuleType, tmp_path: Path, session: str
) -> None:
    here, expected = FakeSession(tmp_path / "here"), FakeSession(tmp_path / "expected")
    outcomes = []
    for fake, run in (
        (here, getattr(noxfile, session)),
        (expected, lambda s: getattr(noxfile, f"_{session}")(s, windows=os.name == "nt")),
    ):
        try:
            run(cast("nox.Session", fake))
        except SessionError as error:
            outcomes.append(str(error))
        else:
            outcomes.append("")

    assert (here.ran, outcomes[0]) == (expected.ran, outcomes[1])


def test_the_push_checks_write_their_logs_in_the_session_s_folder(
    noxfile: ModuleType, tmp_path: Path
) -> None:
    fake = FakeSession(tmp_path, fails=lambda command: command[-1] == "fresh")

    with pytest.raises(SessionError, match=r"fresh failed; see .*push-fresh\.log"):
        _run(noxfile.push, fake)

    assert (tmp_path / "push-fresh.log").read_text(encoding="utf-8") == "ran\n"
    assert [command[-1] for command in fake.ran] == list(noxfile.PUSH_CHECKS)


def test_the_push_passes_once_all_checks_ran(noxfile: ModuleType, tmp_path: Path) -> None:
    assert [c[-1] for c in _run(noxfile.push, FakeSession(tmp_path))] == list(noxfile.PUSH_CHECKS)


@pytest.fixture
def read_only_file(tmp_path: Path) -> Iterator[Path]:
    path = tmp_path / "pack.idx"
    path.write_text("git object", encoding="utf-8")
    path.chmod(stat.S_IREAD)
    yield path
    if path.exists():
        path.chmod(stat.S_IWRITE)


def test_a_read_only_file_in_the_way_is_made_writable_and_removed(
    noxfile: ModuleType, read_only_file: Path
) -> None:
    noxfile._writable_then_retry(os.remove, str(read_only_file), PermissionError())

    assert not read_only_file.exists()
