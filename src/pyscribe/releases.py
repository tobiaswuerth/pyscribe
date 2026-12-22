"""The newest release of PyScribe on PyPI: its version number alone is asked for."""

import json
import logging
import time
from collections.abc import Callable
from functools import partial

import httpx2

PYPI_URL = "https://pypi.org/pypi/pyscribe-app/json"
TIMEOUT = httpx2.Timeout(5.0)
ANSWER_WITHIN_S = 15.0
"""The whole answer, however slowly it trickles in; the timeout bounds each read only."""
ANSWER_LIMIT = 1 << 20
"""PyPI's page of a package with all its releases is far below a megabyte."""
_connect = partial(httpx2.Client, timeout=TIMEOUT)
logger = logging.getLogger(__name__)


class _UnansweredError(Exception):
    pass


def _body(asking: httpx2.Client, clock: Callable[[], float]) -> bytes:
    deadline = clock() + ANSWER_WITHIN_S
    with asking.stream("GET", PYPI_URL) as response:
        response.raise_for_status()
        read = bytearray()
        for chunk in response.iter_bytes():
            read += chunk
            if len(read) > ANSWER_LIMIT or clock() > deadline:
                msg = "the answer is too long or too slow"
                raise _UnansweredError(msg)
        return bytes(read)


def newest_version(
    connect: Callable[[], httpx2.Client] = _connect,
    clock: Callable[[], float] = time.monotonic,
) -> str | None:
    try:
        with connect() as asking:
            answer: object = json.loads(_body(asking, clock))
    except (httpx2.HTTPError, OSError, _UnansweredError, ValueError, RecursionError) as error:
        logger.info("PyPI did not say which version is newest: %s", error)
        return None
    info = answer.get("info") if isinstance(answer, dict) else None
    version = info.get("version") if isinstance(info, dict) else None
    return version if isinstance(version, str) else None
