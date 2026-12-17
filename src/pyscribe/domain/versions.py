def version_numbers(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else None


def is_newer(candidate: str, current: str) -> bool:
    newer, now = version_numbers(candidate), version_numbers(current)
    return newer is not None and now is not None and newer > now
