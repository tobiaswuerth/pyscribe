from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

AudioRule = Literal["never", "transcript", "summary", "export", "1d", "7d", "30d"]
AUDIO_RULES: dict[AudioRule, str] = {
    "never": "Never",
    "transcript": "After the transcription",
    "summary": "After the summary",
    "export": "After the export",
    "1d": "After 1 day",
    "7d": "After 7 days",
    "30d": "After 30 days",
}
_DAYS: dict[AudioRule, int] = {"transcript": 0, "1d": 1, "7d": 7, "30d": 30}


@dataclass(frozen=True, slots=True)
class Milestones:
    created: datetime
    summarized: datetime | None = None
    exported: datetime | None = None


def audio_due(rule: AudioRule, milestones: Milestones) -> datetime | None:
    if rule == "never":
        return None
    if rule in _DAYS:
        return milestones.created.astimezone() + timedelta(days=_DAYS[rule])
    event = milestones.summarized if rule == "summary" else milestones.exported
    return event.astimezone() if event is not None else None


def audio_expired(rule: AudioRule, milestones: Milestones, *, now: datetime) -> bool:
    due = audio_due(rule, milestones)
    return due is not None and now >= due
