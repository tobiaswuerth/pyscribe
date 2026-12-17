import importlib.util
import inspect
from dataclasses import fields
from pathlib import Path
from types import ModuleType

import clock_guard
import pytest
from hang_guards import SESSION_TIMEOUT_S, SESSION_WAIT_S
from inner_sessions import copy_the_conftest_into

from pyscribe.engine import process
from pyscribe.engine.models import ensure_converted
from pyscribe.jobs.manager import JobManager
from pyscribe.jobs.remote_job import RemoteTiming
from pyscribe.summary.process_tree import Win32Jobs
from pyscribe.ui.control.services import Services

READ = """
import time


def read():
    return time.monotonic()
"""
"""Coverage measures a module named like PyScribe's: each sample runs whole."""
WAIT = """
import time


class JobTable:
    def wait_while(self):
        return time.monotonic()
"""


def _sample(tmp_path: Path, name: str, code: str = READ) -> ModuleType:
    source = tmp_path / "sample.py"
    source.write_text(code, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, source)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reads_of(module: ModuleType, function: str) -> list[str]:
    getattr(module, function)()
    found = sorted(read.split(" ")[0] for read in clock_guard.clock_reads)
    clock_guard.clock_reads.clear()
    return found


def test_a_clock_read_of_pyscribe_s_code_is_found(tmp_path: Path) -> None:
    assert _reads_of(_sample(tmp_path, "pyscribe.sample"), "read") == ["pyscribe.sample.read"]


def test_a_clock_read_that_only_bounds_a_wait_is_not_counted(tmp_path: Path) -> None:
    table = _sample(tmp_path, "pyscribe.jobs.table", WAIT).JobTable()

    assert _reads_of(table, "wait_while") == []


def test_clock_reads_of_other_code_are_not_counted(tmp_path: Path) -> None:
    assert _reads_of(_sample(tmp_path, "sample"), "read") == []


def test_the_clocks_pyscribe_takes_by_default_are_the_guarded_ones() -> None:
    defaults = [
        inspect.signature(JobManager).parameters["clock"].default,
        inspect.signature(Win32Jobs).parameters["clock"].default,
        inspect.signature(ensure_converted).parameters["now"].default,
        RemoteTiming().clock,
        next(f.default for f in fields(Services) if f.name == "clock"),
        next(f.default for f in fields(process._Engine) if f.name == "clock"),
    ]

    assert all(default in clock_guard.GUARDED_CLOCKS for default in defaults)


def test_no_module_of_pyscribe_loads_before_the_clock_is_guarded() -> None:
    assert clock_guard.LOADED_FIRST == []


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_test_in_which_pyscribe_s_code_reads_the_real_clock_fails(
    pytester: pytest.Pytester,
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(
        test_timed="""
        import importlib.util


        def test_reads_the_clock(tmp_path):
            source = tmp_path / "late.py"
            source.write_text("import time\\ndef late():\\n    return time.time()\\n")
            spec = importlib.util.spec_from_file_location("pyscribe.late", source)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.late()
        """
    )

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*PyScribe's code read the real clock*pyscribe.late.late*"])


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_test_of_real_audio_devices_may_read_the_real_clock(pytester: pytest.Pytester) -> None:
    copy_the_conftest_into(pytester.path)
    devices = pytester.mkdir("devices")
    (devices / "test_device.py").write_text(
        "import importlib.util\n\n\n"
        "def test_records_in_real_time(tmp_path):\n"
        "    source = tmp_path / 'live.py'\n"
        "    source.write_text('import time\\ndef live():\\n    return time.monotonic()\\n')\n"
        "    spec = importlib.util.spec_from_file_location('pyscribe.live', source)\n"
        "    module = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(module)\n"
        "    module.live()\n",
        encoding="utf-8",
    )

    result = pytester.runpytest_subprocess("devices", timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1)
