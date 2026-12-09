"""Which side to update when the remote worker and this app run different PyScribe versions."""

from pyscribe import __version__


def _version_numbers(version: str) -> tuple[int, ...] | None:
    parts = version.split(".")
    return tuple(int(p) for p in parts) if all(p.isdigit() for p in parts) else None


def update_hint(worker_version: str, app_version: str = __version__) -> str:
    """Which side to update when worker and app disagree; empty if they run the same version."""
    if worker_version == app_version:
        return ""
    worker, app = _version_numbers(worker_version), _version_numbers(app_version)
    if not worker_version or (worker and app and worker < app):
        shown = worker_version or "an older version"
        return f"The worker runs PyScribe {shown}, this app {app_version}: update the worker."
    if worker and app and worker > app:
        return (
            f"The worker runs PyScribe {worker_version}, this app {app_version}: update this app."
        )
    return (
        f"The worker runs PyScribe {worker_version}, this app {app_version}: "
        "update the older of the two."
    )
