# Within a major version these formats only grow. Readers ignore fields they do not know, so an
# older PyScribe reads what a newer one wrote, and fields that were dropped do not break loading.

from pydantic import ConfigDict

STORED = ConfigDict(frozen=True, extra="ignore")
