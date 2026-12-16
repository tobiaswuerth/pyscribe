from datetime import datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.retention import AUDIO_RULES, AudioRule, audio_due, audio_expired

CREATED = datetime(2026, 11, 1, 9, 30).astimezone()


def test_never_keeps_the_audio_however_old() -> None:
    later = CREATED + timedelta(days=10_000)

    assert not audio_expired("never", created=CREATED, now=later)


def test_after_the_transcription_is_due_at_once() -> None:
    assert audio_expired("transcript", created=CREATED, now=CREATED)
    assert AUDIO_RULES["transcript"] == "After the transcription"


@pytest.mark.parametrize(("rule", "days"), [("1d", 1), ("7d", 7), ("30d", 30)])
def test_a_number_of_days_counts_from_when_the_recording_was_made(
    rule: AudioRule, days: int
) -> None:
    due = CREATED + timedelta(days=days)

    assert audio_expired(rule, created=CREATED, now=due)
    early = due - timedelta(seconds=1)
    assert not audio_expired(rule, created=CREATED, now=early)


def test_a_date_without_a_time_zone_counts_as_local_time() -> None:
    week_later = CREATED + timedelta(days=7)

    local = CREATED.replace(tzinfo=None)

    assert audio_expired("7d", created=local, now=week_later)


@given(age=st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=400)))
def test_a_shorter_time_deletes_whatever_a_longer_one_does(age: timedelta) -> None:
    now = CREATED + age
    expired = [
        audio_expired(rule, created=CREATED, now=now) for rule in ("30d", "7d", "1d", "transcript")
    ]

    assert expired == sorted(expired)


def test_the_audio_is_due_when_its_rule_says() -> None:
    assert audio_due("never", created=CREATED) is None
    assert audio_due("transcript", created=CREATED) == CREATED
    assert audio_due("7d", created=CREATED) == CREATED + timedelta(days=7)
    local = CREATED.replace(tzinfo=None)
    assert audio_due("1d", created=local) == CREATED + timedelta(days=1)


@given(
    rule=st.sampled_from(list(AUDIO_RULES)),
    age=st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=400)),
)
def test_the_audio_expires_once_it_is_due(*, rule: AudioRule, age: timedelta) -> None:
    now = CREATED + age
    due = audio_due(rule, created=CREATED)

    expired = audio_expired(rule, created=CREATED, now=now)

    assert expired is (due is not None and now >= due)
