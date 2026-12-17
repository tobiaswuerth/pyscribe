import re

_RELEASE = re.compile(r"[0-9]{1,9}(?:\.[0-9]{1,9})*")
"""Plain ASCII release numbers; a part of nine digits is more than any version needs."""


def version_numbers(version: str) -> tuple[int, ...] | None:
    if not _RELEASE.fullmatch(version):
        return None
    return tuple(int(part) for part in version.split("."))


def is_newer(candidate: str, current: str) -> bool:
    newer, now = version_numbers(candidate), version_numbers(current)
    return newer is not None and now is not None and newer > now
