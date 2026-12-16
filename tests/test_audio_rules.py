from datetime import datetime, timedelta

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pyscribe.domain.retention import AUDIO_RULES, AudioRule, Milestones, audio_due, audio_expired

CREATED = datetime(2026, 11, 1, 9, 30).astimezone()
MADE = Milestones(created=CREATED)
LATER = CREATED + timedelta(days=10_000)


def test_the_rules_are_offered_in_the_order_a_recording_reaches_them() -> None:
    assert list(AUDIO_RULES.values()) == [
        "Never",
        "After the transcription",
        "After the summary",
        "After the export",
        "After 1 day",
        "After 7 days",
        "After 30 days",
    ]


def test_never_keeps_the_audio_however_old() -> None:
    assert not audio_expired("never", MADE, now=LATER)


def test_after_the_transcription_is_due_at_once() -> None:
    assert audio_expired("transcript", MADE, now=CREATED)


@pytest.mark.parametrize(
    ("rule", "event"),
    [("summary", "summarized"), ("export", "exported")],
)
def test_after_the_summary_or_the_export_waits_for_it(rule: AudioRule, event: str) -> None:
    happened = CREATED + timedelta(days=3)
    reached = Milestones(created=CREATED, **{event: happened})

    assert audio_due(rule, MADE) is None
    assert not audio_expired(rule, MADE, now=LATER)
    assert audio_due(rule, reached) == happened
    assert audio_expired(rule, reached, now=happened)
    assert not audio_expired(rule, reached, now=happened - timedelta(seconds=1))


def test_the_summary_does_not_stand_in_for_the_export_or_the_other_way() -> None:
    summarized = Milestones(created=CREATED, summarized=CREATED)
    exported = Milestones(created=CREATED, exported=CREATED)

    assert audio_due("export", summarized) is None
    assert audio_due("summary", exported) is None


@pytest.mark.parametrize(("rule", "days"), [("1d", 1), ("7d", 7), ("30d", 30)])
def test_a_number_of_days_counts_from_when_the_recording_was_made(
    rule: AudioRule, days: int
) -> None:
    due = CREATED + timedelta(days=days)

    assert audio_expired(rule, MADE, now=due)
    early = due - timedelta(seconds=1)
    assert not audio_expired(rule, MADE, now=early)


def test_a_date_without_a_time_zone_counts_as_local_time() -> None:
    week_later = CREATED + timedelta(days=7)
    local = CREATED.replace(tzinfo=None)

    assert audio_expired("7d", Milestones(created=local), now=week_later)
    summarized = Milestones(created=local, summarized=local)
    assert audio_due("summary", summarized) == CREATED


@given(age=st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=400)))
def test_a_shorter_time_deletes_whatever_a_longer_one_does(age: timedelta) -> None:
    now = CREATED + age
    expired = [audio_expired(rule, MADE, now=now) for rule in ("30d", "7d", "1d", "transcript")]

    assert expired == sorted(expired)


def test_the_audio_is_due_when_its_rule_says() -> None:
    assert audio_due("never", MADE) is None
    assert audio_due("transcript", MADE) == CREATED
    assert audio_due("7d", MADE) == CREATED + timedelta(days=7)
    local = CREATED.replace(tzinfo=None)
    assert audio_due("1d", Milestones(created=local)) == CREATED + timedelta(days=1)


_EVENT = st.none() | st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=60))


@given(
    rule=st.sampled_from(list(AUDIO_RULES)),
    age=st.timedeltas(min_value=timedelta(0), max_value=timedelta(days=400)),
    summarized=_EVENT,
    exported=_EVENT,
)
def test_the_audio_expires_once_it_is_due(
    *,
    rule: AudioRule,
    age: timedelta,
    summarized: timedelta | None,
    exported: timedelta | None,
) -> None:
    milestones = Milestones(
        created=CREATED,
        summarized=None if summarized is None else CREATED + summarized,
        exported=None if exported is None else CREATED + exported,
    )
    now = CREATED + age
    due = audio_due(rule, milestones)

    expired = audio_expired(rule, milestones, now=now)

    assert expired is (due is not None and now >= due)
