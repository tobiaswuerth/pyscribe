# Within a major version these formats only grow. Readers ignore fields they do not know, so an
# older PyScribe reads what a newer one wrote, and fields that were dropped do not break loading.

from datetime import UTC, datetime
from typing import Annotated

from pydantic import AfterValidator, ConfigDict

STORED = ConfigDict(frozen=True, extra="ignore")
_FIRST = datetime(1970, 1, 1, tzinfo=UTC)
_LAST_YEAR = 2999


def _placed(time: datetime) -> datetime:
    if _FIRST.year <= time.year <= _LAST_YEAR:
        aware = time if time.tzinfo is not None else time.astimezone()
        if aware >= _FIRST:
            return aware
    msg = f"A date lies between the years {_FIRST.year} and {_LAST_YEAR + 1}."
    raise ValueError(msg)


StoredTime = Annotated[datetime, AfterValidator(_placed)]
"""With a time zone, and one that Windows can show in the local one: it refuses any other."""


def storable(text: str) -> str:
    # Half a character (a lone surrogate) goes into no file and to no window. It comes with a cut
    # emoji, and on Linux with a file name that is no UTF-8.
    return text.encode("utf-8", "replace").decode("utf-8")


StoredText = Annotated[str, AfterValidator(storable)]
