import ast
import importlib
import re
import shlex
import sys
import threading
import tomllib
from pathlib import Path
from typing import IO, cast

import nox
from nox.command import CommandFailed
from repo_files import ROOT, read_pyproject, read_text

from pyscribe.engine.process import TELEMETRY_OFF
from tools.checks import CHECKS


def test_the_coverage_floor_is_enforced_exactly() -> None:
    """Coverage rounds to `precision` before comparing: at 0, 92.84 % passes a floor of 93."""
    report = read_pyproject()["tool"]["coverage"]["report"]

    assert report["fail_under"] > 0
    assert report["precision"] >= 2, "set [tool.coverage.report] precision = 2"


def test_the_ruff_hook_is_the_ruff_in_the_lock_file() -> None:
    config = read_text(".pre-commit-config.yaml")
    hook = re.search(r"ruff-pre-commit\s+rev: \w+\s+# frozen: v([\d.]+)", config)
    packages = tomllib.loads(read_text("uv.lock"))["package"]
    [locked] = [p["version"] for p in packages if p["name"] == "ruff"]

    assert hook, "keep the '# frozen: vX.Y.Z' comment on the ruff-pre-commit rev"
    assert hook[1] == locked, f"set the ruff-pre-commit rev to ruff {locked}, as in uv.lock"


def _local_hooks() -> str:
    config = read_text(".pre-commit-config.yaml")
    return config[config.index("- repo: local") :]


def test_local_hooks_run_in_the_project_environment_and_every_check_has_one() -> None:
    entries = re.findall(r"^\s+entry: (.+)$", _local_hooks(), re.MULTILINE)

    assert all(entry.startswith("uv run ") for entry in entries), "start entries with 'uv run'"
    for name in CHECKS:
        assert f"uv run --no-sync python -m tools {name}" in entries, f"add a hook for {name}"


def test_cognitive_complexity_is_limited_in_all_code() -> None:
    entries = re.findall(r"^\s+entry: (.+)$", _local_hooks(), re.MULTILINE)
    complexipy = read_pyproject()["tool"]["complexipy"]

    assert "uv run --no-sync complexipy" in entries, "add a hook that runs complexipy"
    assert complexipy["max-complexity-allowed"] == 15
    assert set(complexipy["paths"]) == {
        "src",
        "tools",
        "scripts",
        "hardware",
        "tests",
        "noxfile.py",
    }


def test_every_tracked_file_and_its_history_is_scanned_for_secrets() -> None:
    config = read_text(".pre-commit-config.yaml")
    gitleaks = config[config.index("repo: https://github.com/gitleaks/gitleaks") :]
    gitleaks = gitleaks[: gitleaks.index("- repo:")]

    assert re.search(r"rev: [0-9a-f]{40}  # frozen: v\d+\.\d+\.\d+", gitleaks)
    assert re.search(r"- id: gitleaks$", gitleaks, re.MULTILINE), "scan what a commit stages"
    assert re.search(r"entry: gitleaks git --redact ", gitleaks), "scan every commit as well"


def test_sessions_that_load_the_ml_libraries_turn_their_telemetry_off_like_the_engine() -> None:
    """smoke, bench and the models tests load the libraries outside the engine process."""
    noxfile = importlib.import_module("noxfile")
    source = (ROOT / "noxfile.py").read_text(encoding="utf-8")

    assert noxfile.TELEMETRY_OFF == TELEMETRY_OFF
    assert source.count("| TELEMETRY_OFF") == 3, "smoke, bench and _models_env add TELEMETRY_OFF"


def test_the_newest_versions_are_tested_weekly_but_are_not_part_of_the_gate() -> None:
    importlib.import_module("noxfile")
    workflow = read_text(".github", "workflows", "highest.yml")

    assert "highest" in nox.registry.get()
    assert "highest" not in (nox.options.sessions or ())
    assert re.search(r"schedule:\s+- cron: ", workflow)
    assert "nox -s highest" in workflow


def test_the_gate_runs_before_a_commit_and_from_fresh_clones_with_lowest_before_a_push() -> None:
    noxfile = importlib.import_module("noxfile")
    hooks = read_text(".pre-commit-config.yaml")

    assert "lowest" not in (nox.options.sessions or ())
    assert (*(nox.options.sessions or ()), "lowest") == noxfile.FRESH_SESSIONS
    assert "fresh" in noxfile.PUSH_CHECKS
    assert ("fresh-wsl" in noxfile.PUSH_CHECKS) == (sys.platform == "win32")
    assert "entry: uv run --only-group=nox nox -s push\n" in hooks


class _SessionThatWrites:
    def run(self, *_command: str, stdout: IO[str], **_options: object) -> None:
        stdout.write("ran\n")


def test_a_push_check_writes_its_log_where_nox_has_made_no_folder_yet(tmp_path: Path) -> None:
    """A fresh clone has no .nox folder until something creates it."""
    noxfile = importlib.import_module("noxfile")
    logs = tmp_path / ".nox"

    assert noxfile._check_passes(cast("nox.Session", _SessionThatWrites()), "fresh", logs)

    assert (logs / "push-fresh.log").read_text(encoding="utf-8") == "ran\n"


class _SessionThatNotes:
    def __init__(self, failing: str) -> None:
        self.failing = failing
        self.ran: list[tuple[str, int]] = []

    def run(self, *command: str, stdout: IO[str], **_options: object) -> None:
        del stdout
        self.ran.append((command[-1], threading.get_ident()))
        if command[-1] == self.failing:
            raise CommandFailed


def test_the_push_checks_run_one_after_the_other_and_every_one_of_them(tmp_path: Path) -> None:
    """Side by side, the two fresh clones load the machine as two test runs at once."""
    noxfile = importlib.import_module("noxfile")
    session = _SessionThatNotes(failing="first")

    failing = noxfile._failing_checks(cast("nox.Session", session), ["first", "second"], tmp_path)

    assert failing == ["first"]
    assert session.ran == [("first", threading.get_ident()), ("second", threading.get_ident())]


def test_the_real_models_run_weekly_with_their_downloads_cached() -> None:
    importlib.import_module("noxfile")
    workflow = read_text(".github", "workflows", "highest.yml")

    assert "models" in nox.registry.get()
    assert "models" not in (nox.options.sessions or ())  # it downloads about 0.8 GB
    assert ".nox/models-cache" in workflow
    assert importlib.import_module("noxfile").MODELS_CACHE.as_posix().endswith(".nox/models-cache")


def test_every_script_keeps_the_line_breaks_of_its_description_in_the_help() -> None:
    for script in sorted(ROOT.glob("scripts/*.py")) + sorted(ROOT.glob("hardware/*.py")):
        calls = [
            node
            for node in ast.walk(ast.parse(script.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "argparse.ArgumentParser"
        ]
        for call in calls:
            formatter = {k.arg: ast.unparse(k.value) for k in call.keywords}.get("formatter_class")
            assert formatter == "argparse.RawDescriptionHelpFormatter", (
                f"{script.name}: pass formatter_class=argparse.RawDescriptionHelpFormatter"
            )


def test_what_tools_and_editors_write_into_the_folder_is_ignored() -> None:
    ignored = set(read_text(".gitignore").split())

    wanted = {".claude/", ".idea/", ".DS_Store", "build/", "*.egg-info/", ".env", ".venv/", ".nox/"}
    assert wanted <= ignored, f"add {sorted(wanted - ignored)} to .gitignore"


def test_before_a_release_the_property_tests_draw_fresh_examples() -> None:
    nox_file = read_text("noxfile.py")
    session = nox_file[nox_file.index("def properties(") :].split("\n@nox.session", 1)[0]

    assert '"PYSCRIBE_HYPOTHESIS": "fresh"' in session


def test_the_package_has_no_import_cycles_and_each_contained_library_one_owner() -> None:
    contracts = read_pyproject()["tool"]["importlinter"]["contracts"]
    owners = {
        library: contract["allowed_importers"]
        for contract in contracts
        if contract["type"] == "protected"
        for library in contract["protected_modules"]
    }

    assert any(
        c["type"] == "acyclic_siblings" and c["ancestors"] == ["pyscribe"] for c in contracts
    )
    for library in ("torch", "faster_whisper", "pyannote", "onnx_asr", "huggingface_hub"):
        assert len(owners.get(library, [])) == 1, f"give {library} one owning module"


def test_dead_code_is_looked_for_in_the_code_beside_the_tests_alone_too() -> None:
    """A name that only the tests use is dead: the second vulture run reads no test."""
    nox_file = read_text("noxfile.py")
    found = re.search(r"^NON_TEST_CODE = \(([^)]*)\)", nox_file, re.MULTILINE)

    assert found is not None
    read = re.findall(r'"([^"]+)"', found[1])
    assert set(read) == {
        "src",
        "tools",
        "scripts",
        "hardware",
        "noxfile.py",
        "tests/vulture_whitelist_framework.py",
    }
    assert '_gate(session, "vulture", *NON_TEST_CODE)' in nox_file


def test_a_checkout_path_with_a_space_reaches_wsl_as_one_word() -> None:
    noxfile = importlib.import_module("noxfile")
    source = "/mnt/d/My Projects/pyscribe"

    for script in (
        noxfile._wsl_clone_script(f"{source}/.git", "0" * 40),
        noxfile._wsl_mutants_script(source),
    ):
        assert any(word.startswith(source) for word in shlex.split(script)), script
