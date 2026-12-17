import httpx2
import pytest

from pyscribe.domain.versions import is_newer, version_numbers
from pyscribe.releases import PYPI_URL, newest_version


@pytest.mark.parametrize(
    ("candidate", "current"), [("3.3.0", "3.2.0"), ("3.10.0", "3.9.9"), ("4.0", "3.99.1")]
)
def test_a_plain_release_above_this_one_is_newer(candidate: str, current: str) -> None:
    assert is_newer(candidate, current)


@pytest.mark.parametrize(
    ("candidate", "current"),
    [
        ("3.2.0", "3.2.0"),
        ("3.1.9", "3.2.0"),
        ("3.3.0rc1", "3.2.0"),
        ("garbage", "3.2.0"),
        ("3.3.0", "3.2.0.dev4"),
        ("", "3.2.0"),
    ],
)
def test_the_same_an_older_or_an_unreadable_release_is_not_newer(
    candidate: str, current: str
) -> None:
    assert not is_newer(candidate, current)


def test_a_version_is_read_as_its_numbers_or_not_at_all() -> None:
    assert version_numbers("3.12.4") == (3, 12, 4)
    assert version_numbers("3.12.4b1") is None


def _client(handler: httpx2.MockTransport) -> httpx2.Client:
    return httpx2.Client(transport=handler)


def test_the_newest_version_is_read_from_pypi() -> None:
    asked: list[str] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        asked.append(str(request.url))
        return httpx2.Response(200, json={"info": {"version": "3.3.0"}})

    assert newest_version(_client(httpx2.MockTransport(answer))) == "3.3.0"
    assert asked == [PYPI_URL]


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(503, text="down"),
        httpx2.Response(503, json={"info": {"version": "9.9.9"}}),
        httpx2.Response(200, text="not json"),
        httpx2.Response(200, json=["a list"]),
        httpx2.Response(200, json={"info": "no table"}),
        httpx2.Response(200, json={"info": {"version": 3}}),
        httpx2.Response(200, json={}),
    ],
)
def test_an_answer_that_names_no_version_names_none(response: httpx2.Response) -> None:
    assert newest_version(_client(httpx2.MockTransport(lambda _: response))) is None


def test_no_connection_names_no_version() -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        msg = "offline"
        raise httpx2.ConnectError(msg, request=request)

    assert newest_version(_client(httpx2.MockTransport(refuse))) is None
