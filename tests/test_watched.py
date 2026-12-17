import subprocess
import sys

from hang_guards import WAIT_S, Watched


def test_a_watched_process_that_ended_counts_as_ended_once_its_id_is_free() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    watched = Watched(process.pid)

    process.wait(WAIT_S)

    assert watched.ends()
    assert watched.ends()


def test_a_watched_process_is_ended_through_the_system_reference() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    watched = Watched(process.pid)

    watched.end()

    assert watched.ends()
    assert process.wait(WAIT_S) != 0
