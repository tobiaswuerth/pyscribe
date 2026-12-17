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
