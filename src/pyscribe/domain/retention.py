from datetime import datetime, timedelta
from typing import Literal

AudioRule = Literal["never", "transcript", "1d", "7d", "30d"]
AUDIO_RULES: dict[AudioRule, str] = {
    "never": "Never",
    "transcript": "After the transcription",
    "1d": "After 1 day",
    "7d": "After 7 days",
    "30d": "After 30 days",
}
_DAYS: dict[AudioRule, int] = {"transcript": 0, "1d": 1, "7d": 7, "30d": 30}


def audio_due(rule: AudioRule, *, created: datetime) -> datetime | None:
    if rule == "never":
        return None
    return created.astimezone() + timedelta(days=_DAYS[rule])


def audio_expired(rule: AudioRule, *, created: datetime, now: datetime) -> bool:
    due = audio_due(rule, created=created)
    return due is not None and now >= due
