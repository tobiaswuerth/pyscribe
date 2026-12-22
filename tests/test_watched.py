import subprocess
import sys

from hang_guards import PYTHON, WAIT_S, Watched


def test_the_python_a_fake_leaves_behind_is_the_process_that_was_started() -> None:
    process = subprocess.Popen(
        [PYTHON, "-c", "import os; print(os.getpid())"], stdout=subprocess.PIPE
    )

    said, _ = process.communicate(timeout=WAIT_S)

    assert int(said) == process.pid


def test_a_watched_process_that_ended_counts_as_ended_once_its_id_is_free() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    watched = Watched(process.pid)

    process.wait(WAIT_S)

    assert watched.ends()
    assert watched.ends()


def test_a_watched_process_ends_when_it_is_told_to() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    watched = Watched(process.pid)

    watched.end()

    assert watched.ends()
    assert process.wait(WAIT_S) != 0


def test_ending_a_process_that_has_ended_already_does_nothing() -> None:
    with subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE) as process:
        watched = Watched(process.pid)
        process.kill()
        process.wait(WAIT_S)

        watched.end()

    assert watched.ends()
