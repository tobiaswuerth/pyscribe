import asyncio
import logging
from collections.abc import Callable
from typing import Literal

from nicegui import Client, run, ui
from pydantic import ValidationError

from pyscribe.domain.errors import InvalidTransitionError
from pyscribe.domain.formats import storable
from pyscribe.engine.audio_io import AudioDecodeError
from pyscribe.engine.hub import HubError
from pyscribe.jobs.remote_job import RemoteError
from pyscribe.storage.runs import RunStoreError
from pyscribe.storage.settings import SettingsError
from pyscribe.summary.prompt import SummaryError

logger = logging.getLogger(__name__)
USER_ERRORS = (
    ValueError,
    OSError,
    InvalidTransitionError,
    RemoteError,
    AudioDecodeError,
    SettingsError,
    RunStoreError,
    ValidationError,
    SummaryError,
    HubError,
)
Kind = Literal["positive", "negative", "warning", "info"]


class Feedback:
    def __init__(self, client: Client) -> None:
        self.client = client

    def notify(
        self,
        message: str,
        *,
        kind: Kind,
        timeout: int = 5000,
        close_button: str | bool = False,
    ) -> None:
        # Also after an `await`: the page's client says which window.
        with self.client:
            ui.notify(
                storable(message),
                type=kind,
                multi_line=True,
                timeout=timeout,
                close_button=close_button,
            )

    def guard[T](self, action: Callable[[], T]) -> T | None:
        try:
            return action()
        except USER_ERRORS as error:
            self.fail(error)
            return None

    def fail(self, error: Exception, *, persistent: bool = False, before: str = "") -> None:
        logger.warning("Action failed: %s", error, exc_info=error)
        if persistent:
            self.notify(f"{before}{error}", kind="negative", timeout=0, close_button="OK")
        else:
            self.notify(f"{before}{error}", kind="negative", timeout=8000)

    def ok(self, action: Callable[[], object]) -> bool:
        def apply() -> bool:
            action()
            return True

        return self.guard(apply) is True


class Background:
    def __init__(self, feedback: Feedback) -> None:
        self._feedback = feedback
        self.busy = asyncio.Lock()
        self.listeners: list[Callable[[], None]] = []

    async def offload[T](self, action: Callable[[], T]) -> T | None:
        async with self.busy:
            for listener in self.listeners:
                listener()
            try:
                return await run.io_bound(action)
            except USER_ERRORS as error:
                self._feedback.fail(error)
                return None
