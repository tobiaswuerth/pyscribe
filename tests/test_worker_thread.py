import sys

import pytest
from hang_guards import WAIT_S


def test_a_worker_left_running_does_not_keep_python_from_exiting(
    pytester: pytest.Pytester,
) -> None:
    script = pytester.makepyfile(
        left_running="""
        from pyscribe.ui.control.worker import Worker

        worker = Worker("left-running")


        def run() -> None:
            with worker.lock:
                while not worker.stopping:
                    worker.lock.wait(3600)


        worker.start(run)
        print("left a worker running")
        """
    )

    result = pytester.run(sys.executable, script, timeout=WAIT_S)

    assert result.ret == 0
    result.stdout.fnmatch_lines(["left a worker running"])
