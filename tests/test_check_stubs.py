import gc
import multiprocessing as mp
import os
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from hang_guards import WAIT_S, Sending, joined, received
from sample_repo import write_repo

from tools.stubs import stubbed_modules, stubs, stubtest_output


def test_stubs_are_found_by_library_name_with_namespace_packages_spelled_out(
    tmp_path: Path,
) -> None:
    typings = tmp_path / "typings"
    for name in ("alpha/__init__.pyi", "beta.pyi", "ns/inner/__init__.pyi", "ns/other.pyi"):
        write_repo(typings, {name: ""})

    assert stubbed_modules(typings) == ["alpha", "beta", "ns.inner", "ns.other"]


def test_a_stub_that_disagrees_with_its_library_is_reported_but_a_partial_one_is_not(
    tmp_path: Path,
) -> None:
    write_repo(tmp_path / "typings", {"lib.pyi": ""})
    asked: list[tuple[Sequence[str], Path]] = []
    said = (
        'lib.f is inconsistent, stub does not have parameter "extra"\n'
        'lib.g is inconsistent, runtime parameter "x" is not keyword-only\n'
        "lib.C is inconsistent, metaclass differs\n"
        "lib.Word is not present at runtime\n"
        "\n"
        'lib.h is inconsistent, stub parameter "index" differs from runtime parameter "n"\n'
    )

    def compare(modules: Sequence[str], typings: Path) -> str:
        asked.append((modules, typings))
        return said

    problems = stubs(tmp_path, compare)

    assert asked == [(["lib"], tmp_path / "typings")]
    fix = "; fix the stub to match the library."
    assert problems == [
        "typings: lib.Word is not present at runtime" + fix,
        'typings: lib.h is inconsistent, stub parameter "index" differs from runtime parameter "n"'
        + fix,
    ]


@pytest.mark.parametrize(
    ("platform", "checked"),
    [
        ("win32", ["common", "pyaudiowpatch"]),
        ("linux", ["common", "soundcard"]),
        ("darwin", ["catap", "common", "sounddevice"]),
    ],
)
def test_a_stub_of_a_library_that_installs_on_one_os_is_checked_on_that_os_only(
    tmp_path: Path, platform: str, checked: list[str]
) -> None:
    names = ["common", "pyaudiowpatch", "soundcard", "sounddevice", "catap"]
    write_repo(tmp_path / "typings", {f"{name}.pyi": "" for name in names})
    asked: list[Sequence[str]] = []

    def compare(modules: Sequence[str], typings: Path) -> str:
        del typings
        asked.append(modules)
        return ""

    assert stubs(tmp_path, compare, platform=platform) == []
    assert sorted(asked[0]) == checked


_ADDS = "def add(first, second):\n    return first + second\n"
_NEVER_LOADS = "import threading\n\nwhile True:\n    threading.Event().wait(1)\n"


def _demo_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str = _ADDS) -> Path:
    library = tmp_path / "lib"
    write_repo(library, {"stubbed_demo.py": source})
    monkeypatch.syspath_prepend(str(library))
    stub = {"stubbed_demo.pyi": "def add(first: int, other: int) -> int: ...\n"}
    return write_repo(tmp_path / "typings", stub)


@pytest.mark.parametrize("before", [None, "elsewhere"])
def test_the_real_stubtest_compares_a_stub_with_the_installed_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: str | None
) -> None:
    typings = _demo_library(tmp_path, monkeypatch)
    if before is None:
        monkeypatch.delenv("MYPYPATH", raising=False)
    else:
        monkeypatch.setenv("MYPYPATH", before)

    output = stubtest_output(["stubbed_demo"], typings, timeout_s=WAIT_S)

    # mypy calls it a stub "argument" up to some version and a stub "parameter" after
    assert re.search(
        r'stubbed_demo\.add is inconsistent, stub (argument|parameter) "other"', output
    )
    assert os.environ.get("MYPYPATH") == before


def _objects_left_by_comparing(typings: Path, result: Sending[int]) -> None:
    before = len(gc.get_objects())
    stubtest_output(["stubbed_demo"], typings, timeout_s=WAIT_S)
    gc.collect()
    result.send(len(gc.get_objects()) - before)


def test_comparing_stubs_leaves_mypys_model_of_the_libraries_out_of_the_asking_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """About two million objects: in the test run they slowed every later garbage collection."""
    typings = _demo_library(tmp_path, monkeypatch)
    context = mp.get_context("spawn")  # a fresh interpreter, unaffected by other tests' imports
    answers, result = context.Pipe(duplex=False)
    process = context.Process(target=_objects_left_by_comparing, args=(typings, result))
    process.start()
    left: int = received(answers)
    joined(process)

    assert left < 5_000


def test_a_stubtest_that_does_not_answer_in_time_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    typings = _demo_library(tmp_path, monkeypatch, _NEVER_LOADS)

    with pytest.raises(TimeoutError, match=r"stubtest gave no report within 0 s"):
        stubtest_output(["stubbed_demo"], typings, timeout_s=0)

    assert mp.active_children() == []


def test_a_stubtest_that_ends_without_a_report_says_so(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match=r"stubtest ended \(exit code 2\) without a report"):
        stubtest_output(["--no-such-option"], tmp_path, timeout_s=WAIT_S)
