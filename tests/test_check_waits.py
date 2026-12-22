from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.checks import CHECKS
from tools.waits import unbounded_waits, waits

UNBOUNDED = (
    "import subprocess\n"
    "def f(thread, event, future, queue, lock, process, condition):\n"
    "    thread.join()\n"
    "    event.wait()\n"
    "    future.result()\n"
    "    queue.get()\n"
    "    lock.acquire()\n"
    "    process.communicate(b'')\n"
    "    subprocess.run(['x'], check=True)\n"
    "    condition.wait_for(ready)\n"
)
BOUNDED = (
    "import subprocess\n"
    "def f(thread, event, future, queue, lock, process, items):\n"
    "    thread.join(5)\n"
    "    event.wait(timeout=1)\n"
    "    future.result(timeout=2)\n"
    "    queue.get(timeout=1)\n"
    "    lock.acquire(blocking=False)\n"
    "    lock.acquire(timeout=1)\n"
    "    process.communicate(b'', timeout=3)\n"
    "    subprocess.run(['x'], check=True, timeout=9)\n"
    "    ', '.join(items)\n"
    "    {}.get('key')\n"
    "    wait()\n"
)


def test_a_wait_without_a_timeout_is_found_and_one_with_a_timeout_is_not() -> None:
    found = unbounded_waits({"tools/a.py": UNBOUNDED, "src/b.py": BOUNDED})

    assert [problem.split(" ")[0] for problem in found] == [
        f"tools/a.py:{line}" for line in range(3, 11)
    ]
    assert found[0] == (
        "tools/a.py:3 thread.join() waits without a timeout; give it the shortest one that "
        "suits, and handle the wait running out."
    )


def test_the_waits_of_a_repository_are_read_beside_the_tests_only(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "src/pyscribe/a.py": "def f(t):\n    t.join()\n",
            "hardware/b.py": "def f(e):\n    e.wait()\n",
            "noxfile.py": "def f(q):\n    q.get()\n",
            "tests/test_c.py": "def f(t):\n    t.join()\n",
            "tools/d.py": "",
            "scripts/e.py": "",
        },
    )

    assert [problem.split(" ")[0] for problem in waits(root)] == [
        "hardware/b.py:2",
        "noxfile.py:2",
        "src/pyscribe/a.py:2",
    ]
    assert CHECKS["waits"] is waits


@pytest.mark.parametrize(
    "source",
    [
        "event.wait(None)\n",
        "thread.join(timeout=None)\n",
        "queue.get(True)\n",
        "queue.get(block=True)\n",
        "lock.acquire(True)\n",
        "future.result(None)\n",
        "lock.acquire(timeout=-1)\n",
        "lock.acquire(True, -1)\n",
        "condition.wait_for(ready, None)\n",
        "import subprocess as sp\nsp.run(['x'])\n",
        "from subprocess import run\nrun(['x'])\n",
        "from subprocess import check_output as out\nout(['x'])\n",
        "futures.wait(pending, timeout=None)\n",
        "queue.put(item, timeout=None)\n",
        "queue.get(block=1)\n",
        "future.exception()\n",
        "selector.select()\n",
        "import select\nselect.select(r, w, x)\n",
        "import select\nselect.select(r, w, x, None)\n",
        "import subprocess\nsubprocess.getoutput('x')\n",
        "import concurrent.futures\nconcurrent.futures.wait(pending)\n",
        "import concurrent.futures as cf\ncf.as_completed(pending)\n",
        "from concurrent.futures import wait\nwait(pending)\n",
        "from concurrent import futures\nfutures.wait(pending, None)\n",
        "from concurrent.futures import as_completed as done\ndone(pending)\n",
        "import asyncio\nasyncio.wait(tasks)\n",
        "import asyncio as aio\naio.wait(tasks, timeout=None)\n",
        "from asyncio import wait as pause\npause(tasks)\n",
        "from concurrent.futures import wait as w\nw(pending, timeout=None)\n",
        "from concurrent.futures import as_completed as ac\nac(pending, timeout=None)\n",
        "from asyncio import wait as aw\naw(tasks, timeout=None)\n",
        "import asyncio\nasyncio.tasks.wait(tasks)\n",
        "from asyncio import tasks\ntasks.wait(tasks)\n",
        "import asyncio\nasyncio.as_completed(tasks)\n",
        "import asyncio\nasyncio.wait_for(task, None)\n",
        "from asyncio import wait_for\nwait_for(task, None)\n",
        "from asyncio.tasks import wait_for as wf\nwf(task, None)\n",
        "from select import select\nselect(r, w, x)\n",
        "from select import select as ready\nready(r, w, x, None)\n",
        "import subprocess\nwith subprocess.Popen(['x']) as p:\n    p.kill()\n",
        "from subprocess import Popen\nwith open('x') as f, Popen(['x']):\n    pass\n",
    ],
)
def test_a_wait_told_outright_to_block_is_found(source: str) -> None:
    assert len(unbounded_waits({"src/a.py": source})) == 1


@pytest.mark.parametrize(
    "source",
    [
        "queue.get(False)\n",
        "lock.acquire(False)\n",
        "settings.get('key', None)\n",
        "parser.get(raw=True)\n",
        "from subprocess import run\nrun(['x'], timeout=3)\n",
        "import subprocess as sp\nsp.Popen(['x'])\n",
        "process.communicate(data, 5)\n",
        "import select\nselect.select(r, w, x, 1.0)\n",
        "selector.select(0.5)\n",
        "logger.exception('failed')\n",
        "ui.notification('Adding a file', timeout=None)\n",
        "event.wait(timeout_s)\n",
        "wait(tasks)\n",
        "import concurrent.futures as cf\ncf.wait(pending, 5)\n",
        "import concurrent.futures as cf\ncf.as_completed(pending, timeout_s)\n",
        "from concurrent.futures import wait\nwait(pending, timeout=2)\n",
        "import asyncio\nasyncio.wait(tasks, timeout=timeout_s)\n",
        "import asyncio\nasyncio.wait_for(task, 3)\n",
        "from asyncio import wait_for\nwait_for(task, 3)\n",
        "from select import select\nselect(r, w, x, 1.0)\n",
        "with Popen(['x']) as p:\n    pass\n",
    ],
)
def test_a_wait_that_cannot_block_for_ever_is_not_found(source: str) -> None:
    assert unbounded_waits({"src/a.py": source}) == []
