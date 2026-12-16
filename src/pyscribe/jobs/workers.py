import logging
from collections.abc import Callable

from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import Resuming
from pyscribe.storage.settings import TranscriptionSettings

logger = logging.getLogger(__name__)


type WorkerRunner = Callable[[TranscriptionSettings], Resuming | None]


def remote_runner(settings: TranscriptionSettings) -> RemoteRunner | None:
    if not settings.remote_url:
        return None
    return RemoteRunner(settings.remote_url, settings.remote_token)


def worker_runner(settings: TranscriptionSettings) -> RemoteRunner | None:
    if settings.backend != "remote":
        return None
    try:
        return remote_runner(settings)
    except ValueError as error:
        # Transcribing tells the user about the address; the app still starts.
        logger.warning("Not following the jobs left on the worker: %s", error)
        return None
