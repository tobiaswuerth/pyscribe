from pathlib import Path

import pytest
from sample_repo import write_repo

from tools.checks import CHECKS
from tools.semaphores import semaphore_holders, semaphores


@pytest.mark.parametrize(
    "source",
    [
        "import multiprocessing as mp\nmp.Queue()\n",
        "import multiprocessing\nmultiprocessing.get_context('spawn').SimpleQueue()\n",
        "context.Queue()\n",
        "SPAWN.Event()\n",
        "from multiprocessing import Lock\nLock()\n",
        "from multiprocessing import JoinableQueue as Jobs\nJobs()\n",
        "import multiprocessing as mp\nmp.Value('i', 0)\n",
        "import multiprocessing as mp\nmp.get_context('spawn').Array('i', 3)\n",
        "from multiprocessing import Pool\nPool(2)\n",
        "from concurrent.futures import ProcessPoolExecutor\nProcessPoolExecutor(2)\n",
        "import concurrent.futures as cf\ncf.ProcessPoolExecutor()\n",
        "from concurrent import futures\nfutures.ProcessPoolExecutor()\n",
    ],
)
def test_a_multiprocessing_object_that_holds_a_semaphore_is_found(source: str) -> None:
    [problem] = semaphore_holders({"tests/a.py": source})

    assert problem.startswith("tests/a.py:")
    assert "context.Pipe(duplex=False)" in problem


@pytest.mark.parametrize(
    "source",
    [
        "import threading\nthreading.Event()\n",
        "from threading import Lock\nLock()\n",
        "import queue\nqueue.SimpleQueue()\n",
        "import asyncio\nasyncio.Queue()\n",
        "import asyncio.queues\nasyncio.queues.Queue()\n",
        "context.Pipe(duplex=False)\n",
        "class Queue:\n    pass\nQueue()\n",
        "import multiprocessing.dummy as threads\nthreads.Queue()\n",
        "import multiprocessing\nmultiprocessing.dummy.Lock()\n",
        "import anyio\nanyio.Event()\n",
        "from trio import Lock\nLock()\n",
        "from multiprocessing import Process\nProcess(target=print)\n",
        "from concurrent.futures import ThreadPoolExecutor\nThreadPoolExecutor(2)\n",
        "import concurrent.futures as cf\ncf.ThreadPoolExecutor()\n",
        "factories[0]()\n",
    ],
)
def test_a_thread_s_queue_or_lock_is_not_found(source: str) -> None:
    assert semaphore_holders({"src/a.py": source}) == []


def test_the_tests_and_the_code_beside_them_are_read(tmp_path: Path) -> None:
    root = write_repo(
        tmp_path,
        {
            "tests/test_a.py": "context.Queue()\n",
            "src/pyscribe/b.py": "context.Lock()\n",
            "docs/c.py": "context.Queue()\n",
            **dict.fromkeys(("tools/d.py", "scripts/e.py", "hardware/f.py", "noxfile.py"), ""),
        },
    )

    found = semaphores(root)

    assert [problem.split(" ")[0] for problem in found] == [
        "src/pyscribe/b.py:1",
        "tests/test_a.py:1",
    ]
    assert CHECKS["semaphores"] is semaphores
