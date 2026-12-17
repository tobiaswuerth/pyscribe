from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from controller_harness import Wiring, running_controller
from fakes import FakeClock

from pyscribe import __version__
from pyscribe.ui.control.controller import AppController
from pyscribe.ui.control.updates import CHECK_EVERY_S

NEWER = "999.0.0"


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@contextmanager
def _controller(
    tmp_path: Path, clock: FakeClock, answers: list[str | None]
) -> Iterator[AppController]:
    def newest() -> str | None:
        return answers.pop(0) if answers else None

    with running_controller(tmp_path, clock, Wiring(newest_version=newest)) as controller:
        yield controller


def test_a_newer_release_is_offered_once_checked(tmp_path: Path, clock: FakeClock) -> None:
    with _controller(tmp_path, clock, [NEWER]) as controller:
        assert controller.updates.due()
        before = controller.updates.available()
        controller.updates.check()

        assert (before, controller.updates.available()) == (None, NEWER)
        assert not controller.updates.due()


@pytest.mark.parametrize("answer", [__version__, "0.0.1", None])
def test_this_release_an_older_one_or_none_offers_nothing(
    tmp_path: Path, clock: FakeClock, answer: str | None
) -> None:
    with _controller(tmp_path, clock, [answer]) as controller:
        controller.updates.check()

        assert controller.updates.available() is None


def test_pypi_is_asked_again_a_day_later(tmp_path: Path, clock: FakeClock) -> None:
    with _controller(tmp_path, clock, [None, NEWER]) as controller:
        controller.updates.check()
        clock.advance(CHECK_EVERY_S - 1)
        early = controller.updates.due()
        clock.advance(1)

        assert (early, controller.updates.due()) == (False, True)
        controller.updates.check()
        assert controller.updates.available() == NEWER


def test_a_release_hidden_stays_hidden_until_the_next_one(tmp_path: Path, clock: FakeClock) -> None:
    with _controller(tmp_path, clock, [NEWER, NEWER, "1000.0.0"]) as controller:
        controller.updates.check()
        controller.updates.dismiss()
        hidden = controller.updates.available()
        controller.updates.check()
        still = controller.updates.available()
        controller.updates.check()

        assert (hidden, still, controller.updates.available()) == (None, None, "1000.0.0")


def test_with_the_check_off_pypi_is_not_asked_and_nothing_is_offered(
    tmp_path: Path, clock: FakeClock
) -> None:
    with _controller(tmp_path, clock, [NEWER]) as controller:
        controller.updates.set_enabled(enabled=False)
        due = controller.updates.due()
        controller.updates.check()

        assert (due, controller.updates.available()) == (False, None)
        assert controller._settings.current.check_updates is False


def test_hiding_when_no_release_is_known_keeps_the_one_hidden(
    tmp_path: Path, clock: FakeClock
) -> None:
    with _controller(tmp_path, clock, [NEWER, None]) as controller:
        controller.updates.check()
        controller.updates.dismiss()
        clock.advance(CHECK_EVERY_S)
        controller.updates.check()
        controller.updates.dismiss()

        assert controller._settings.current.skipped_version == NEWER
