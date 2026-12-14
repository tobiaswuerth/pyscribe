from datetime import datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.retention import AudioRule, audio_expired

CREATED = datetime(2026, 11, 1, 9, 30).astimezone()


def test_never_keeps_the_audio_however_old() -> None:
    later = CREATED + timedelta(days=10_000)

    assert not audio_expired("never", created=CREATED, summarized=True, now=later)


@pytest.mark.parametrize("summarized", [True, False])
def test_after_the_summary_asks_only_for_the_summary(*, summarized: bool) -> None:
    assert (
        audio_expired("summary", created=CREATED, summarized=summarized, now=CREATED) is summarized
    )


@pytest.mark.parametrize(("rule", "days"), [("1d", 1), ("7d", 7), ("30d", 30)])
def test_a_number_of_days_counts_from_when_the_recording_was_made(
    rule: AudioRule, days: int
) -> None:
    due = CREATED + timedelta(days=days)

    assert audio_expired(rule, created=CREATED, summarized=False, now=due)
    early = due - timedelta(seconds=1)
    assert not audio_expired(rule, created=CREATED, summarized=True, now=early)


def test_a_date_without_a_time_zone_counts_as_local_time() -> None:
    week_later = CREATED + timedelta(days=7)

    local = CREATED.replace(tzinfo=None)

    assert audio_expired("7d", created=local, summarized=False, now=week_later)


@given(
    age=st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=400)),
    summarized=st.booleans(),
)
def test_a_shorter_time_deletes_whatever_a_longer_one_does(
    *, age: timedelta, summarized: bool
) -> None:
    now = CREATED + age
    expired = [
        audio_expired(rule, created=CREATED, summarized=summarized, now=now)
        for rule in ("30d", "7d", "1d")
    ]

    assert expired == sorted(expired)
