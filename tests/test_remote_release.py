"""Jobs a crashed app left on the worker are deleted there, and nowhere else."""

import httpx2
import pytest
from remote_harness import (
    FAST,
    JOB_URL,
    URL,
    Handler,
    Wire,
    timeouts,
    unreachable,
)

from pyscribe.jobs.remote import RemoteError, RemoteRunner


def _release(handler: Handler, reference: str) -> tuple[bool, Wire]:
    wire = Wire(handler)
    runner = RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST)
    return runner.release(reference), wire


def test_an_orphaned_job_is_deleted_on_the_worker_with_a_bounded_request() -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), JOB_URL)

    assert released
    assert wire.sent == ["DELETE /v1/jobs/run-1"]
    assert wire.requests[0].headers["authorization"] == "Bearer fixture-token"
    assert timeouts(wire) == [{"connect": 5.0, "read": 5.0, "write": 5.0, "pool": 5.0}]
    assert wire.client.is_closed


def test_an_orphaned_job_the_worker_no_longer_has_is_released_too() -> None:
    released, _ = _release(lambda _request: httpx2.Response(404), JOB_URL)

    assert released


@pytest.mark.parametrize(
    "reference",
    [
        "http://other-worker.example/v1/jobs/run-1",
        f"{URL}/v1/jobs/../health",
        f"{URL}/v1/jobs/",
        f"{URL}/v1/health",
        "",
    ],
)
def test_a_reference_to_somewhere_else_is_left_alone_and_never_gets_the_token(
    reference: str,
) -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), reference)

    assert not released
    assert wire.requests == []


@pytest.mark.parametrize(
    "handler",
    [unreachable, lambda _request: httpx2.Response(409), lambda _request: httpx2.Response(401)],
    ids=["unreachable", "still stopping", "token rejected"],
)
def test_an_orphan_that_cannot_be_deleted_now_raises_so_it_is_kept(handler: Handler) -> None:
    with pytest.raises((httpx2.HTTPError, RemoteError)):
        _release(handler, JOB_URL)


def test_the_client_keeps_its_normal_timeout_after_deleting_an_orphan() -> None:
    wire = Wire(lambda _request: httpx2.Response(204))
    normal = wire.client.timeout

    RemoteRunner(URL, "fixture-token", client=lambda: wire.client, timing=FAST).release(JOB_URL)

    assert wire.client.timeout == normal


def test_a_reference_that_is_not_a_job_of_this_worker_is_not_released() -> None:
    released, wire = _release(lambda _request: httpx2.Response(204), f"{URL}/v1/jobs/")

    assert released is False
    assert wire.requests == []
