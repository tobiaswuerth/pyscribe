from pyscribe import __version__
from pyscribe.domain.versions import version_numbers


def update_hint(worker_version: str, app_version: str = __version__) -> str:
    if worker_version == app_version:
        return ""
    worker, app = version_numbers(worker_version), version_numbers(app_version)
    if not worker_version or (worker and app and worker < app):
        shown = f"PyScribe {worker_version}" if worker_version else "an older PyScribe"
        return f"The worker runs {shown}, this app {app_version}: update the worker."
    if worker and app and worker > app:
        return (
            f"The worker runs PyScribe {worker_version}, this app {app_version}: update this app."
        )
    return (
        f"The worker runs PyScribe {worker_version}, this app {app_version}: "
        "update the older of the two."
    )
