"""Checks on the repository itself and on import side effects."""

import ast
import importlib
import math
import multiprocessing as mp
import re
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, cast

import nox
import pytest
from fakes import WAIT_S

from pyscribe.domain.transcription import PRESETS
from pyscribe.engine.process import TELEMETRY_OFF
from pyscribe.jobs.protocol import DEFAULT_PORT
from tools.checks import CHECKS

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


DIRECTION_CONTROLS = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069]")
"""Marks and overrides that change how text reads without being seen (Trojan Source)."""


@pytest.mark.parametrize("path", _text_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_text_files_are_clean_utf8(path: Path) -> None:
    data = path.read_bytes()
    assert not data.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM: rewrite the file without it"
    text = data.decode("utf-8")  # raises if the file is not UTF-8
    found = [m for m in MOJIBAKE if m in text]
    assert not found, f"mis-encoded characters {found}: the file was saved in the wrong encoding"
    hidden = sorted({f"U+{ord(c):04X}" for c in DIRECTION_CONTROLS.findall(text)})
    assert not hidden, f"invisible direction controls {hidden}: write them as \\u escapes"


def test_no_comment_hangs_on_a_closing_bracket() -> None:
    """A trailing comment can make the formatter spread a call over lines it would not need.

    Put the comment on its own line above the statement instead.
    """
    hanging = re.compile(r"^[ \t]+[)\]}]+  # ", re.MULTILINE)
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{text.count('\n', 0, match.start()) + 1}"
        for path in _text_files()
        if path.suffix == ".py"
        for text in [path.read_text(encoding="utf-8")]
        for match in hanging.finditer(text)
    ]
    assert found == []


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
    loaded = result.get(timeout=WAIT_S)
    process.join(timeout=WAIT_S)
    assert not process.is_alive()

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


CUBLAS_OF_THE_OLDEST_CUDA_12_TORCH = (12, 6)
"""`--torch-backend auto` picks torch's CUDA 12.6 build for drivers 560-569; it pins cuBLAS 12.6."""


def test_the_cublas_floor_admits_the_cublas_every_cuda_12_torch_pins() -> None:
    [cublas] = [d for d in _pyproject()["project"]["dependencies"] if "nvidia-cublas-cu12" in d]
    floor = re.search(r">=\s*(\d+)\.(\d+)", cublas)

    assert floor is not None, "give nvidia-cublas-cu12 a lower bound"
    assert (int(floor[1]), int(floor[2])) <= CUBLAS_OF_THE_OLDEST_CUDA_12_TORCH, (
        "a higher floor makes the install fail next to torch's CUDA 12.6 build"
    )


def test_every_readme_link_works_on_pypi() -> None:
    """PyPI shows the README without the repository: relative paths and anchors lead nowhere."""
    targets = re.findall(r"\]\(([^)\s]+)", _text("README.md"))

    assert targets, "the README has links"
    relative = [t for t in targets if not t.startswith("https://")]
    assert relative == [], "write these as https://github.com/tobiaswuerth/pyscribe/... URLs"


def test_the_readme_shows_the_worker_default_port() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert f"http://gpu-box:{DEFAULT_PORT}" in readme, f"use port {DEFAULT_PORT} in the README"


def test_the_coverage_floor_is_enforced_exactly() -> None:
    """Coverage rounds to `precision` before comparing: at 0, 92.84 % passes a floor of 93."""
    report = _pyproject()["tool"]["coverage"]["report"]

    assert report["fail_under"] > 0
    assert report["precision"] >= 2, "set [tool.coverage.report] precision = 2"


def test_a_plain_uv_sync_keeps_the_cuda_build_of_torch() -> None:
    """`uv run` syncs the default groups; without gpu it swaps CUDA torch for the CPU build."""
    uv = _pyproject()["tool"]["uv"]

    assert "gpu" in uv["default-groups"], "keep gpu in [tool.uv] default-groups"
    for package in ("torch", "torchaudio"):
        sources = {s["group"]: s["index"] for s in uv["sources"][package]}
        assert sources == {"cpu": "pytorch-cpu", "gpu": "pytorch-cu132"}, package


def test_every_pytorch_package_comes_from_the_index_of_its_torch_build() -> None:
    """PyPI's Linux torchcodec needs CUDA torch; next to the CPU build it fails to load."""
    pyproject = _pyproject()
    groups, sources = pyproject["dependency-groups"], pyproject["tool"]["uv"]["sources"]

    for package in ("torch", "torchaudio", "torchcodec"):
        for group in ("cpu", "gpu"):
            named = [d for d in groups[group] if re.match(rf"{package}(?![\w.-])", d)]
            assert named, f"add {package} to the {group} group"
        cpu = [s for s in sources[package] if s["group"] == "cpu"]
        assert cpu == [{"index": "pytorch-cpu", "group": "cpu"}], package


def test_ci_runs_the_oldest_supported_python() -> None:
    requires = _pyproject()["project"]["requires-python"]
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    oldest = requires.removeprefix(">=").split(",")[0]
    assert f'UV_PYTHON: "{oldest}"' in ci, f"set UV_PYTHON to {oldest} in ci.yml"


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _text(*parts: str) -> str:
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_the_readme_states_the_download_sizes_of_the_presets() -> None:
    sizes = [preset.download_gb for preset in PRESETS]
    stated = re.search(r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) GB", _text("README.md"))

    assert stated, "state the model download sizes in the README as 'N to M GB'"
    assert (float(stated[1]), float(stated[2])) == (min(sizes), max(sizes)), (
        f"the README says {stated[0]}; the presets range from {min(sizes)} to {max(sizes)} GB"
    )


def test_the_typed_classifier_is_backed_by_a_marker_file() -> None:
    assert "Typing :: Typed" in _pyproject()["project"]["classifiers"]
    assert (ROOT / "src" / "pyscribe" / "py.typed").read_bytes() == b""


def test_torch_floors_agree_between_the_dependencies_and_the_groups() -> None:
    config = _pyproject()
    requirements = {
        "project": config["project"]["dependencies"],
        "cpu": config["dependency-groups"]["cpu"],
        "gpu": config["dependency-groups"]["gpu"],
    }
    floors = {
        (place, match[1]): match[2]
        for place, listed in requirements.items()
        for requirement in listed
        if (match := re.match(r"(torch|torchaudio)>=([\d.]+)$", requirement))
    }

    assert len(floors) == 6, "list torch and torchaudio with a minimum in all three places"
    for package in ("torch", "torchaudio"):
        assert {floors[place, package] for place in requirements} == {floors["project", package]}


def test_the_ruff_hook_is_the_ruff_in_the_lock_file() -> None:
    config = _text(".pre-commit-config.yaml")
    hook = re.search(r"ruff-pre-commit\s+rev: \w+\s+# frozen: v([\d.]+)", config)
    packages = tomllib.loads(_text("uv.lock"))["package"]
    [locked] = [p["version"] for p in packages if p["name"] == "ruff"]

    assert hook, "keep the '# frozen: vX.Y.Z' comment on the ruff-pre-commit rev"
    assert hook[1] == locked, f"set the ruff-pre-commit rev to ruff {locked}, as in uv.lock"


def test_local_hooks_run_in_the_project_environment_and_every_check_has_one() -> None:
    entries = re.findall(r"^\s+entry: (.+)$", _text(".pre-commit-config.yaml"), re.MULTILINE)

    assert all(entry.startswith("uv run ") for entry in entries), "start entries with 'uv run'"
    for name in CHECKS:
        assert f"uv run --no-sync python -m tools {name}" in entries, f"add a hook for {name}"


def test_dependabot_leaves_the_pytorch_packages_to_the_pytorch_indexes() -> None:
    config = _pyproject()
    gpu = config["dependency-groups"]["gpu"]
    triton = [re.split(r"[^\w-]", d, maxsplit=1)[0] for d in gpu if d.startswith("triton")]
    held_back = {*config["tool"]["uv"]["sources"], *triton}
    ignored = set(re.findall(r'dependency-name: "?([\w-]+)"?', _text(".github", "dependabot.yml")))

    assert {"torch", "torchaudio", "torchcodec", "triton-windows"} <= held_back
    assert held_back <= ignored, f"add {sorted(held_back - ignored)} to dependabot's ignore list"


def test_sessions_that_load_the_ml_libraries_turn_their_telemetry_off_like_the_engine() -> None:
    """smoke, bench and the models tests load the libraries outside the engine process."""
    noxfile = importlib.import_module("noxfile")
    source = (ROOT / "noxfile.py").read_text(encoding="utf-8")

    assert noxfile.TELEMETRY_OFF == TELEMETRY_OFF
    assert source.count("| TELEMETRY_OFF") == 3, "smoke, bench and _models_env add TELEMETRY_OFF"


def test_the_newest_versions_are_tested_weekly_but_are_not_part_of_the_gate() -> None:
    importlib.import_module("noxfile")  # registers the sessions
    workflow = _text(".github", "workflows", "highest.yml")

    assert "highest" in nox.registry.get()
    assert "highest" not in (nox.options.sessions or ())
    assert re.search(r"schedule:\s+- cron: ", workflow)
    assert "nox -s highest" in workflow


def test_the_gate_runs_before_a_commit_and_from_fresh_clones_with_lowest_before_a_push() -> None:
    noxfile = importlib.import_module("noxfile")
    hooks = _text(".pre-commit-config.yaml")

    assert "lowest" not in (nox.options.sessions or ())
    assert (*(nox.options.sessions or ()), "lowest") == noxfile.FRESH_SESSIONS
    assert "fresh" in noxfile.PUSH_CHECKS
    assert ("fresh-wsl" in noxfile.PUSH_CHECKS) == (sys.platform == "win32")
    assert "entry: uv run --only-group=nox nox -s push\n" in hooks


class _SessionThatWrites:
    """Stands in for a nox session: `run` writes one line to the output it is given."""

    def run(self, *_command: str, stdout: IO[str], **_options: object) -> None:
        stdout.write("ran\n")


def test_a_push_check_writes_its_log_where_nox_has_made_no_folder_yet(tmp_path: Path) -> None:
    """A fresh clone has no .nox folder until something creates it."""
    noxfile = importlib.import_module("noxfile")
    logs = tmp_path / ".nox"

    assert noxfile._check_passes(cast("nox.Session", _SessionThatWrites()), "fresh", logs)

    assert (logs / "push-fresh.log").read_text(encoding="utf-8") == "ran\n"


def test_the_real_models_run_weekly_with_their_downloads_cached() -> None:
    importlib.import_module("noxfile")  # registers the sessions
    workflow = _text(".github", "workflows", "highest.yml")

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


def _unchecked_joins(source: str) -> list[int]:
    """Lines that join a thread or process with a timeout and do not look whether it ended.

    The statement after the join must use `<what was joined>.is_alive()`.
    """
    lines = []
    for node in ast.walk(ast.parse(source)):
        for block in (getattr(node, name, None) for name in ("body", "orelse", "finalbody")):
            if not isinstance(block, list) or not block:
                continue
            for statement, after in zip(block, [*block[1:], None], strict=True):
                match statement:
                    case ast.Expr(
                        value=ast.Call(func=ast.Attribute(attr="join") as join) as call
                    ) if call.args or call.keywords:
                        checked = f"{ast.unparse(join.value)}.is_alive()"
                        if after is None or checked not in ast.unparse(after):
                            lines.append(statement.lineno)
    return sorted(lines)


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("t.join(5)\n", [1]),
        ("t.join(timeout=5)\nx = 1\n", [1]),
        ("for t in ts:\n    t.join(5)\n", [2]),
        ("t.join(5)\nassert not t.is_alive()\n", []),
        ("t.join(5)\nended = not t.is_alive()\n", []),
        ("t.join(5)\nassert not other.is_alive()\n", [1]),
        ("t.join()\n", []),  # no timeout: it cannot pass silently
        ("text = ', '.join(parts)\n", []),
    ],
)
def test_unchecked_joins_are_found(source: str, flagged: list[int]) -> None:
    assert _unchecked_joins(source) == flagged


def test_every_join_with_a_timeout_in_the_tests_looks_whether_it_ended() -> None:
    """A join that times out returns silently; the test then goes on as if the work had ended."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _unchecked_joins(path.read_text(encoding="utf-8"))
    ]

    assert found == [], (
        "assert not <it>.is_alive() right after these joins, or wrap the threads in "
        f"fakes.threads_end(): {found}"
    )


TEST_TIMEOUT_S = float(_pyproject()["tool"]["pytest"]["ini_options"]["timeout"])
"""What pytest-timeout gives a test. On Windows it then ends the whole xdist worker, and CI shows
only "worker crashed", without the test's own message."""
_WAITS = {"wait", "join", "wait_idle", "wait_finished", "get", "result", "settimeout"}
_FIRST_IS_TIME = {"wait", "join", "settimeout"}
"""Waits whose first positional is the time (Queue.get and dict.get take other positionals)."""
_WAIT_FUNCTIONS = {"wait_until", "returns_within"}
_WAITS_FOREVER_UNLESS_TIMED = {"wait", "join", "result"}
"""Event.wait, Thread.join and Future.result without a time wait for good (a getter called get
does not, so get is not among them)."""
ENGINE_PROCESS_ONLY = {"engine_targets.py"}
"""Runs only in spawned engine processes, where a long wait stands for work that never ends: the
test process never waits for it."""


def _wait_seconds(call: ast.Call) -> float | None:
    """Return how many seconds a call waits, if it is a wait whose number is written out."""
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)
    if name not in _WAITS | _WAIT_FUNCTIONS:
        return None
    given = [k.value for k in call.keywords if k.arg in {"timeout", "seconds"}]
    if name in _WAITS_FOREVER_UNLESS_TIMED and not given and not call.args:
        return math.inf
    if name in _FIRST_IS_TIME and call.args:
        given.append(call.args[0])
    if name in _WAIT_FUNCTIONS and len(call.args) > 1:  # (what to wait for, how long)
        given.append(call.args[1])
    numbers = [v.value for v in given if isinstance(v, ast.Constant)]
    return next((float(n) for n in numbers if isinstance(n, int | float)), None)


def _marked_timeout(node: ast.AST) -> float | None:
    for decorator in getattr(node, "decorator_list", []):
        match decorator:
            case ast.Call(args=[ast.Constant(value=int() | float() as seconds)]) if (
                ast.unparse(decorator.func) == "pytest.mark.timeout"
            ):
                return float(seconds)
    return None


def _long_waits(source: str, limit: float) -> list[int]:
    """Lines whose wait is as long as the test may run (its own timeout mark, else `limit`)."""
    lines = []
    for top in ast.parse(source).body:
        allowed = _marked_timeout(top) or limit
        lines += [
            node.lineno
            for node in ast.walk(top)
            if isinstance(node, ast.expr)
            and (waits := _waited(node)) is not None
            and waits >= allowed
        ]
        lines += [
            default.lineno
            for node in ast.walk(top)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
            for name, default in _defaults(node.args)
            if re.search("timeout|deadline|seconds|wait", name)
            and isinstance(default.value, int | float)
            and default.value >= allowed
        ]
    return sorted(lines)


def _defaults(arguments: ast.arguments) -> list[tuple[str, ast.Constant]]:
    """Pair each parameter that has a written-out default with that default."""
    return [
        (name, value)
        for name, value in _default_expressions(arguments)
        if isinstance(value, ast.Constant)
    ]


def _waited(node: ast.expr) -> float | None:
    """Return the seconds a wait, or a deadline made as `monotonic() + N`, allows if written out."""
    match node:
        case ast.Call():
            return _wait_seconds(node)
        case ast.BinOp(
            op=ast.Add(),
            left=ast.Call(func=clock),
            right=ast.Constant(value=int() | float() as seconds),
        ) if ast.unparse(clock).endswith("monotonic"):
            return float(seconds)
    return None


@pytest.mark.parametrize(
    ("source", "flagged"),
    [
        ("def test():\n    done.wait(30)\n", [2]),
        ("def test():\n    server.settimeout(30)\n", [2]),
        ("def test():\n    manager.wait_idle(timeout=60)\n", [2]),
        ("def test():\n    queue.get(timeout=30)\n", [2]),
        ("def test():\n    wait_until(ready, timeout=45)\n", [2]),
        ("def test():\n    wait_until(ready, 60)\n", [2]),
        ("def test():\n    assert returns_within(stop, 45)\n", [2]),
        ("def poll():\n    end = time.monotonic() + 120\n", [2]),
        ("def poll():\n    end = monotonic() + 29\n", []),
        ("def events(job, deadline_s: float = 60.0):\n    pass\n", [1]),
        ("async def until(ready, deadline_s=30):\n    pass\n", [1]),
        ("def helper(*, timeout=45):\n    pass\n", [1]),
        ("def arrivals(blocks, age_s=40.0):\n    pass\n", []),
        ("def events(job, deadline_s=WAIT_S):\n    pass\n", []),
        ("class Fake:\n    def save(self):\n        self.gate.wait(30)\n", [3]),
        ("def test():\n    done.wait(29)\n", []),
        ("def test():\n    done.wait(WAIT_S)\n", []),
        ("def test():\n    mapping.get(30)\n", []),
        ("@pytest.mark.timeout(60)\ndef test():\n    done.wait(45)\n", []),
        ("class Fake:\n    def read(self):\n        self.gate.wait()\n", [3]),  # forever
        ("def test():\n    worker.join()\n", [2]),
        ("def test():\n    future.result()\n", [2]),
        ("def test():\n    future.result(timeout=WAIT_S)\n", []),
        ("def test():\n    done.wait(timeout=WAIT_S)\n", []),
        ("def test():\n    names = registry.get()\n", []),  # a getter, not a queue
    ],
)
def test_long_waits_are_found(source: str, flagged: list[int]) -> None:
    assert _long_waits(source, limit=30) == flagged


def test_every_wait_in_the_tests_ends_before_the_test_timeout() -> None:
    """Then a hang fails as an assertion that names what was awaited, also on Windows."""
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        if path.name not in ENGINE_PROCESS_ONLY
        for line in _long_waits(path.read_text(encoding="utf-8"), TEST_TIMEOUT_S)
    ]

    assert found == [], f"wait at most fakes.WAIT_S (or mark the test's timeout): {found}"


def test_the_longest_wait_leaves_the_test_time_to_report() -> None:
    assert WAIT_S <= TEST_TIMEOUT_S - 10


def _long_default_waits(sources: Sequence[str], limit: float) -> dict[str, str]:
    """Map each function or class whose wait parameter defaults to `limit` s or more to it.

    A call that leaves the parameter out waits that long. Defaults may name a module constant.
    """
    found: dict[str, str] = {}
    for source in sources:
        tree = ast.parse(source)
        constants = {
            target.id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Constant)
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
            if isinstance(target, ast.Name)
        }
        for node in tree.body:
            init = [n for n in getattr(node, "body", []) if getattr(n, "name", "") == "__init__"]
            function = node if isinstance(node, ast.FunctionDef) else next(iter(init), None)
            if not isinstance(node, ast.FunctionDef | ast.ClassDef) or function is None:
                continue
            for name, default in _default_expressions(cast("ast.FunctionDef", function).args):
                seconds = constants.get(default.id) if isinstance(default, ast.Name) else None
                if isinstance(default, ast.Constant):
                    seconds = default.value
                if re.search("timeout|deadline|wait", name) and (
                    isinstance(seconds, int | float) and seconds >= limit
                ):
                    found[node.name] = name
    return found


def _default_expressions(arguments: ast.arguments) -> list[tuple[str, ast.expr]]:
    """Pair each parameter that has a default with the expression it defaults to."""
    positional = [*arguments.posonlyargs, *arguments.args][-len(arguments.defaults) or None :]
    pairs = [
        *zip(positional if arguments.defaults else [], arguments.defaults, strict=True),
        *zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True),
    ]
    return [(arg.arg, value) for arg, value in pairs if value is not None]


def _calls_left_to_long_defaults(source: str, long_defaults: dict[str, str]) -> list[int]:
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called = func.attr if isinstance(func, ast.Attribute) else ast.unparse(func)
        wanted = long_defaults.get(called)
        if wanted is not None and wanted not in {k.arg for k in node.keywords}:
            lines.append(node.lineno)
    return sorted(lines)


LIBRARY = (
    "TIMEOUT_S = 600.0\n"
    "class Cli:\n"
    "    def __init__(self, command=None, timeout_s: float = TIMEOUT_S) -> None: ...\n"
    "def output(modules, timeout_s=600.0): ...\n"
    "def quick(timeout_s=5): ...\n"
    "def window(outage_limit_s=120.0): ...\n"
)


def test_waits_that_default_to_longer_than_a_test_may_run_are_found() -> None:
    long_defaults = _long_default_waits([LIBRARY], limit=30)
    calls = "Cli(FAKE)\nCli(FAKE, timeout_s=WAIT_S)\noutput(m)\nquick()\nlib.output(m)\n"

    assert long_defaults == {"Cli": "timeout_s", "output": "timeout_s"}
    assert _calls_left_to_long_defaults(calls, long_defaults) == [1, 3, 5]


def test_no_test_waits_as_long_as_a_default_made_for_real_use() -> None:
    """Such as the ten minutes Claude may take: a hang should fail the test before its timeout."""
    modules = [*sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "tools").rglob("*.py"))]
    code = [path.read_text(encoding="utf-8") for path in modules]
    long_defaults = _long_default_waits(code, TEST_TIMEOUT_S)
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in sorted((ROOT / "tests").rglob("*.py"))
        for line in _calls_left_to_long_defaults(path.read_text(encoding="utf-8"), long_defaults)
    ]

    assert {"ClaudeCli", "stubtest_output"} <= set(long_defaults)
    assert found == [], f"pass a shorter wait, such as fakes.WAIT_S: {found}"


def test_what_tools_and_editors_write_into_the_folder_is_ignored() -> None:
    ignored = set(_text(".gitignore").split())

    wanted = {".claude/", ".idea/", ".DS_Store", "build/", "*.egg-info/", ".env", ".venv/", ".nox/"}
    assert wanted <= ignored, f"add {sorted(wanted - ignored)} to .gitignore"


@pytest.mark.parametrize("workflow", ["ci.yml", "highest.yml"])
def test_every_workflow_step_runs_in_bash_on_every_os(workflow: str) -> None:
    """Windows runners default to PowerShell, where "$SESSION" is not the environment variable."""
    text = _text(".github", "workflows", workflow).replace("\r\n", "\n")

    assert re.search(r"^defaults:\n  run:\n    shell: bash\b", text, re.MULTILINE), (
        f"give {workflow} defaults: run: shell: bash"
    )


@pytest.mark.parametrize(
    ("workflow", "job"), [("ci.yml", "checks"), ("ci.yml", "tests"), ("highest.yml", "highest")]
)
def test_linux_jobs_that_import_soundcard_start_a_sound_server_first(
    workflow: str, job: str
) -> None:
    """The soundcard library connects to PulseAudio when imported; the runners have none."""
    text = _text(".github", "workflows", workflow).replace("\r\n", "\n")
    jobs = re.split(r"^  (?=[a-z-]+:\n)", text, flags=re.MULTILINE)
    [found] = [j for j in jobs if j.startswith(f"{job}:")]

    assert "pulseaudio --start" in found, f"start a PulseAudio server in {workflow}'s {job} job"


@pytest.mark.parametrize("session", ["alone", "lowest", "stubs"])
@pytest.mark.parametrize("os_name", ["windows-latest", "macos-latest"])
def test_ci_runs_the_sessions_that_depend_on_the_platform_on_every_os(
    session: str, os_name: str
) -> None:
    ci = _text(".github", "workflows", "ci.yml")

    assert f"- {{os: {os_name}, session: {session}}}" in ci
    assert "runs-on: ${{ matrix.os }}" in ci


def test_two_quick_pushes_release_one_after_the_other_and_tag_the_published_commit() -> None:
    ci = _text(".github", "workflows", "ci.yml")
    jobs = re.split(r"^  (?=[a-z-]+:\n)", ci, flags=re.MULTILINE)
    release_jobs = [
        j for j in jobs if j.startswith(("release-plan:", "publish:", "github-release:"))
    ]

    assert len(release_jobs) == 3
    for job in release_jobs:
        assert re.search(
            r"concurrency:\s+group: release[^\n]*\n\s+cancel-in-progress: false", job
        ), job
    assert "skip-existing: true" in ci
    assert "git log --first-parent --reverse -G" in ci, "tag the commit whose build is on PyPI"
    assert '--target "$target"' in ci
