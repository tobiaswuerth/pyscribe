from datetime import datetime, timedelta
from typing import Literal

AudioRule = Literal["never", "summary", "1d", "7d", "30d"]
AUDIO_RULES: dict[AudioRule, str] = {
    "never": "Never",
    "summary": "After the summary",
    "1d": "After 1 day",
    "7d": "After 7 days",
    "30d": "After 30 days",
}
_DAYS: dict[AudioRule, int] = {"1d": 1, "7d": 7, "30d": 30}


def audio_expired(rule: AudioRule, *, created: datetime, summarized: bool, now: datetime) -> bool:
    if rule == "never":
        return False
    if rule == "summary":
        return summarized
    return now - created.astimezone() >= timedelta(days=_DAYS[rule])
