import logging
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager

import httpx2

from pyscribe.jobs.runners import CancelSignal

TIMEOUT = httpx2.Timeout(30.0, connect=10.0)
UPLOAD_TIMEOUT = httpx2.Timeout(30.0, connect=10.0, read=600.0)
"""The worker answers an upload only after storing it, which takes a while for long recordings."""
ANSWER_WITHIN_S = 120.0
"""The longest a status request may take; the client's own timeouts end one long before."""
CANCEL_TIMEOUT = httpx2.Timeout(5.0)
"""For the requests that abort a job: an unreachable worker must not make Abort wait."""
CLOSED_MEANWHILE = (httpx2.RemoteProtocolError, httpx2.ReadError, httpx2.WriteError)
"""A connection kept open for the next request, which the worker or a proxy closed as it came."""
_BODY_LIMIT = 200
logger = logging.getLogger(__name__)


class UnreachableError(Exception):
    """The worker cannot answer right now: a network error, or a 5xx from it or a proxy."""


class AbortedError(Exception):
    """Abort came while a request was in flight."""


def detail(response: httpx2.Response) -> str:
    try:
        said = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        said = None
    text = said if isinstance(said, str) else response.text
    text = " ".join(text.split())
    return text if len(text) <= _BODY_LIMIT else f"{text[:_BODY_LIMIT]}..."


@contextmanager
def use_timeout(client: httpx2.Client, timeout: httpx2.Timeout) -> Iterator[None]:
    # The client's timeout is changed in place; its user is one thread.
    normal, client.timeout = client.timeout, timeout
    try:
        yield
    finally:
        client.timeout = normal


def _get_once_more(client: httpx2.Client, url: str, cancel: CancelSignal) -> httpx2.Response:
    try:
        return client.get(url)
    except CLOSED_MEANWHILE:
        if cancel.is_set():
            raise
        return client.get(url)


def get_unless_aborted(
    client: httpx2.Client, url: str, cancel: CancelSignal, timeout_s: float = ANSWER_WITHIN_S
) -> httpx2.Response:
    """GET on a thread of its own, so that Abort need not wait for a slow worker.

    The request that is cut off ends when the client is closed. One with no answer after
    `timeout_s` counts as an outage, as an unreachable worker does.
    """
    outcome: queue.Queue[httpx2.Response | Exception | None] = queue.Queue()

    def get() -> None:
        try:
            outcome.put(_get_once_more(client, url, cancel))
        except Exception as error:
            logger.debug("The status request ended with an error", exc_info=True)
            outcome.put(error)

    threading.Thread(target=get, name="remote-poll", daemon=True).start()
    with cancel.on_set(lambda: outcome.put(None)):
        try:
            first = outcome.get(timeout=timeout_s)
        except queue.Empty:
            msg = f"The worker sent no answer within {timeout_s:g} s."
            raise UnreachableError(msg) from None
    if first is None:
        raise AbortedError
    if isinstance(first, Exception):
        raise first
    return first
