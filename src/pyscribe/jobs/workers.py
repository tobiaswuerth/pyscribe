import logging
from collections.abc import Callable

from pyscribe.jobs.remote import RemoteRunner
from pyscribe.jobs.runners import Resuming
from pyscribe.storage.settings import TranscriptionSettings

logger = logging.getLogger(__name__)


type WorkerRunner = Callable[[TranscriptionSettings], Resuming | None]


def worker_runner(settings: TranscriptionSettings) -> RemoteRunner | None:
    if settings.backend != "remote" or not settings.remote_url:
        return None
    try:
        return RemoteRunner(settings.remote_url, settings.remote_token)
    except ValueError as error:
        # Transcribing tells the user about the address; the app still starts.
        logger.warning("Not following the jobs left on the worker: %s", error)
        return None
