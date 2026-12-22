import os

import pytest
from hang_guards import SESSION_TIMEOUT_S, SESSION_WAIT_S
from inner_sessions import copy_the_conftest_into

STARTS_A_PROCESS = """
import multiprocessing as mp

from hang_guards import hang, joined


def test_starts_a_process():
    process = mp.get_context("spawn").Process(target=hang, daemon=True)
    process.start()
    if {stops}:
        process.kill()
        joined(process)
"""


@pytest.mark.timeout(SESSION_TIMEOUT_S)
@pytest.mark.parametrize(("stops", "outcomes"), [(False, {"errors": 1}), (True, {})])
def test_a_test_that_leaves_a_process_running_fails(
    pytester: pytest.Pytester, *, stops: bool, outcomes: dict[str, int]
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(test_process=STARTS_A_PROCESS.format(stops=stops))

    result = pytester.runpytest_subprocess(timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1, **outcomes)
    if not stops:
        result.stdout.fnmatch_lines(["*left processes running*SpawnProcess*"])


FAILS_OR_PASSES = """
from pathlib import Path


def test_fails():
    (Path.home() / "AppData" / "Local").mkdir(parents=True)
    assert False


def test_passes():
    pass
"""


@pytest.mark.timeout(SESSION_TIMEOUT_S)
def test_a_failed_test_lists_the_processes_running_when_it_failed(
    pytester: pytest.Pytester,
) -> None:
    copy_the_conftest_into(pytester.path)
    pytester.makepyfile(test_outcome=FAILS_OR_PASSES)

    result = pytester.runpytest_subprocess("-rA", timeout=SESSION_WAIT_S)

    result.assert_outcomes(passed=1, failed=1)
    listed = [line for line in result.outlines if "processes when it failed" in line]
    assert len(listed) == 1
    result.stdout.re_match_lines([rf" *{os.getpid()} +\d+ "])
    # Windows PowerShell, which lists them, leaves a start-up file in a home with that folder.
    result.stdout.no_fnmatch_line("*wrote into the default home*")
