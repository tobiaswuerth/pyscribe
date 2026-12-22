from collections.abc import Callable, Iterator

import httpx2
import pytest

from pyscribe.domain.versions import is_newer, version_numbers
from pyscribe.releases import ANSWER_LIMIT, ANSWER_WITHIN_S, PYPI_URL, newest_version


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


def _client(handler: httpx2.MockTransport) -> Callable[[], httpx2.Client]:
    return lambda: httpx2.Client(transport=handler)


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


@pytest.mark.parametrize("odd", ["\u00b2.0", "3.\u00b3", "\uff19.0", "3.3.0\n"])
def test_a_version_of_other_digits_is_never_newer(odd: str) -> None:
    assert version_numbers(odd) is None
    assert not is_newer(odd, "3.2.0")


def test_a_version_of_absurd_length_is_never_newer() -> None:
    absurd = "1" * 5000 + ".0"

    assert version_numbers(absurd) is None
    assert not is_newer(absurd, "3.2.0")


def test_an_answer_nested_past_any_parser_names_none() -> None:
    deep = b"[" * 100_000 + b"]" * 100_000

    answer = httpx2.MockTransport(lambda _: httpx2.Response(200, content=deep))

    assert newest_version(_client(answer)) is None


def test_an_answer_longer_than_any_release_note_is_not_read_to_its_end() -> None:
    sent: list[int] = []

    def endless() -> Iterator[bytes]:
        while True:
            sent.append(1)
            yield b" " * 65_536

    answer = httpx2.MockTransport(lambda _: httpx2.Response(200, content=endless()))

    assert newest_version(_client(answer)) is None
    assert len(sent) * 65_536 <= ANSWER_LIMIT + 65_536 * 2


def test_an_answer_that_trickles_past_its_time_is_given_up() -> None:
    ticks = iter([0.0, ANSWER_WITHIN_S + 1, ANSWER_WITHIN_S + 2, ANSWER_WITHIN_S + 3])

    def trickle() -> Iterator[bytes]:
        yield b'{"info": '
        yield b'{"version": "999.0.0"}}'

    answer = httpx2.MockTransport(lambda _: httpx2.Response(200, content=trickle()))

    assert newest_version(_client(answer), clock=lambda: float(next(ticks))) is None


def test_certificates_that_cannot_be_read_name_no_version() -> None:
    def no_certificates() -> httpx2.Client:
        """As for an SSL_CERT_FILE that names a file which is gone."""
        raise FileNotFoundError(2, "No such file or directory")

    assert newest_version(no_certificates) is None
