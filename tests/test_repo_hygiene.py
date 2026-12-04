"""Checks on the repository itself and on import side effects."""

import importlib
import multiprocessing as mp
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from pyscribe.jobs.protocol import DEFAULT_PORT

if TYPE_CHECKING:
    from multiprocessing.queues import Queue

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".pyi", ".toml", ".md", ".json", ".yaml", ".yml", ".txt", ".cfg"}
SKIP_DIRS = {"__pycache__", "recordings", "build", "dist"}
"""Skipped besides every hidden folder (.venv, .git, tool caches, editor settings)."""
CHECKED_HIDDEN_DIRS = {".github"}
# What umlauts and dashes turn into when UTF-8 is read as cp1252 and saved again (PowerShell 5.1).
MOJIBAKE = tuple(c.encode().decode("cp1252") for c in "äöüßéÄÖÜ\N{EN DASH}")


def _skipped(folder: str) -> bool:
    hidden = folder.startswith(".") and folder not in CHECKED_HIDDEN_DIRS
    return hidden or folder in SKIP_DIRS


def _text_files() -> list[Path]:
    found = []
    for folder, subfolders, files in ROOT.walk():
        subfolders[:] = sorted(d for d in subfolders if not _skipped(d))  # prune: never enter .venv
        found += [folder / f for f in sorted(files) if Path(f).suffix in TEXT_SUFFIXES]
    return found


@pytest.mark.parametrize("path", _text_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_text_files_are_clean_utf8(path: Path) -> None:
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM: rewrite the file without it"
    text = data.decode("utf-8")  # raises if the file is not UTF-8
    found = [m for m in MOJIBAKE if m in text]
    assert not found, f"mis-encoded characters {found}: the file was saved in the wrong encoding"


HEAVY = ("torch", "faster_whisper", "pyannote", "onnx_asr", "transformers", "ctranslate2")


def _loaded_heavy_modules(result: "Queue[list[str]]") -> None:
    importlib.import_module("pyscribe.app")
    importlib.import_module("pyscribe.worker.server")
    result.put(sorted(m for m in HEAVY if m in sys.modules))


def test_starting_the_app_does_not_load_ml_libraries() -> None:
    context = mp.get_context("spawn")  # a fresh interpreter, unaffected by other tests' imports
    result: Queue[list[str]] = context.Queue()
    process = context.Process(target=_loaded_heavy_modules, args=(result,))
    process.start()
    loaded = result.get(timeout=120)
    process.join(timeout=30)

    assert loaded == []


def _locked_version(packages: list[dict[str, object]], dependency: dict[str, str]) -> str:
    """Return the version a lock entry's dependency resolves to (named only if ambiguous)."""
    if "version" in dependency:
        return dependency["version"]
    [version] = [p["version"] for p in packages if p["name"] == dependency["name"]]
    return str(version)


def test_the_gpu_build_installs_the_windows_triton_matching_torch() -> None:
    """Without Triton, torch's CUDA build warns on import; on Windows it comes as triton-windows."""
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    [pyscribe] = [p for p in packages if p["name"] == "pyscribe-app"]
    gpu = {d["name"]: d for d in pyscribe["dev-dependencies"]["gpu"]}
    assert gpu.get("triton-windows", {}).get("marker") == "sys_platform == 'win32'", (
        "add triton-windows to the gpu group for Windows only"
    )

    [cuda_torch] = [p for p in packages if p["name"] == "torch" and "+cu" in p["version"]]
    [triton] = [d for d in cuda_torch["dependencies"] if d["name"] == "triton"]
    wanted = _locked_version(packages, triton).split(".")[:2]
    [windows] = [p["version"] for p in packages if p["name"] == "triton-windows"]
    assert windows.split(".")[:2] == wanted, (
        f"pin triton-windows to {'.'.join(wanted)}.x, the Triton the locked torch uses on Linux"
    )


def test_the_readme_shows_the_worker_default_port() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert f"http://gpu-box:{DEFAULT_PORT}" in readme, f"use port {DEFAULT_PORT} in the README"


def test_the_coverage_floor_is_enforced_exactly() -> None:
    """Coverage rounds to `precision` before comparing: at 0, 92.84 % passes a floor of 93."""
    report = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"][
        "coverage"
    ]["report"]

    assert report["fail_under"] > 0
    assert report["precision"] >= 2, "set [tool.coverage.report] precision = 2"


def test_a_plain_uv_sync_keeps_the_cuda_build_of_torch() -> None:
    """`uv run` syncs the default groups; without gpu it swaps CUDA torch for the CPU build."""
    uv = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]

    assert "gpu" in uv["default-groups"], "keep gpu in [tool.uv] default-groups"
    for package in ("torch", "torchaudio"):
        sources = {s["group"]: s["index"] for s in uv["sources"][package]}
        assert sources == {"cpu": "pytorch-cpu", "gpu": "pytorch-cu128"}, package


def test_every_pytorch_package_comes_from_the_index_of_its_torch_build() -> None:
    """PyPI's Linux torchcodec needs CUDA torch; next to the CPU build it fails to load."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    groups, sources = pyproject["dependency-groups"], pyproject["tool"]["uv"]["sources"]

    for package in ("torch", "torchaudio", "torchcodec"):
        for group in ("cpu", "gpu"):
            named = [d for d in groups[group] if re.match(rf"{package}(?![\w.-])", d)]
            assert named, f"add {package} to the {group} group"
        cpu = [s for s in sources[package] if s["group"] == "cpu"]
        assert cpu == [{"index": "pytorch-cpu", "group": "cpu"}], package


def test_ci_runs_the_oldest_supported_python() -> None:
    requires = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "requires-python"
    ]
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    oldest = requires.removeprefix(">=").split(",")[0]
    assert f'UV_PYTHON: "{oldest}"' in ci, f"set UV_PYTHON to {oldest} in ci.yml"
