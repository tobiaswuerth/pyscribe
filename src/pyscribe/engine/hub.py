# Light on purpose (no torch): the app asks this before it starts an engine. The token is kept where
# Hugging Face's own tools keep it (huggingface_hub's token file), so the engine process and the
# `hf` command use it too.

import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, cast

import huggingface_hub
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils.tqdm import tqdm as hub_tqdm

from pyscribe.domain.errors import UserError
from pyscribe.domain.transcription import (
    DIARIZATION_FILES,
    DIARIZATION_REPO,
    ModelPreset,
)
from pyscribe.engine.api import Report
from pyscribe.engine.models import whisper_model_path

TERMS_URL = f"https://huggingface.co/{DIARIZATION_REPO}"
TOKENS_URL = "https://huggingface.co/settings/tokens"
SIGNUP_URL = "https://huggingface.co/join"
UNAUTHORIZED = 401


HUB_ERRORS: tuple[type[Exception], ...] = (HfHubHTTPError,)


def http_status(error: Exception) -> int | None:
    return error.response.status_code if isinstance(error, HfHubHTTPError) else None


def stored_token() -> str | None:
    # The token Hugging Face's own tools use (`uvx --from huggingface_hub hf auth login`, HF_TOKEN).
    return huggingface_hub.get_token()


class Access(StrEnum):
    GRANTED = "granted"
    TERMS_NOT_ACCEPTED = "terms-not-accepted"
    REJECTED = "rejected"
    """The token is not valid (mistyped, revoked or expired)."""


class HubError(RuntimeError):
    pass


def _check_access(token: str) -> Access:
    try:
        huggingface_hub.auth_check(DIARIZATION_REPO, token=token)
    except RepositoryNotFoundError as error:  # GatedRepoError is one; 401 means a bad token
        if isinstance(error, GatedRepoError) and error.response.status_code != UNAUTHORIZED:
            return Access.TERMS_NOT_ACCEPTED
        return Access.REJECTED
    except (HfHubHTTPError, OSError) as error:
        msg = f"Could not reach Hugging Face ({error}). Check the internet connection."
        raise HubError(msg) from error
    return Access.GRANTED


def _store_token(token: str) -> None:
    huggingface_hub.login(token=token, add_to_git_credential=False, skip_if_logged_in=False)


def _cached(repo: str, filename: str) -> bool:
    return isinstance(huggingface_hub.try_to_load_from_cache(repo, filename), str)


REPORT_STEPS = 100
"""A download reports each hundredth it has done: enough for a percentage."""


class _Written:
    """The bytes the byte bars of one download count, from all its threads."""

    def __init__(self, on_progress: Callable[[float], None]) -> None:
        self.lock = threading.Lock()
        self._steps = 0
        self._on_progress = on_progress

    def reached(self, done: float, total: float) -> None:
        steps = min(math.floor(done * REPORT_STEPS / total), REPORT_STEPS)
        with self.lock:
            if steps <= self._steps:
                return
            self._steps = steps
        self._on_progress(min(done / total, 1.0))


class _BarInit(Protocol):
    def __call__(self, bar: hub_tqdm, /, *args: object, **options: object) -> None: ...


_BAR_INIT: _BarInit = cast("_BarInit", hub_tqdm.__init__)
"""huggingface_hub's own, untyped."""


def _counting(written: _Written) -> type[hub_tqdm]:
    class Counting(hub_tqdm):
        """snapshot_download counts its files and bytes with bars of the class it is given."""

        # tqdm starts its monitor thread while it holds its lock, which a bar finalized on that
        # thread needs too: the lowest supported tqdm deadlocked so.
        monitor_interval = 0

        def __init__(self, *args: object, **options: object) -> None:
            self._bytes = options.get("unit") == "B"
            self._done = 0.0
            _BAR_INIT(self, *args, **options)

        def update(self, n: float | None = 1) -> bool | None:
            if self._bytes:
                with written.lock:
                    self._done += n or 0
                    total = self.total
                if total:
                    written.reached(self._done, total)
            shown: bool | None = super().update(n)
            return shown

    return Counting


class Download(Protocol):
    def __call__(
        self, repo: str, files: tuple[str, ...], on_progress: Callable[[float], None], /
    ) -> None: ...


class _Snapshot(Protocol):
    def __call__(
        self, repo_id: str, /, *, allow_patterns: list[str], tqdm_class: type[hub_tqdm]
    ) -> object: ...


def download_files(
    repo: str,
    files: tuple[str, ...],
    on_progress: Callable[[float], None],
    /,
    *,
    snapshot: _Snapshot = huggingface_hub.snapshot_download,
) -> None:
    snapshot(repo, allow_patterns=list(files), tqdm_class=_counting(_Written(on_progress)))


@dataclass(frozen=True, slots=True)
class HuggingFace:
    """Tests replace the functions that touch the network."""

    check_access: Callable[[str], Access] = _check_access
    store_token: Callable[[str], None] = _store_token
    token: Callable[[], str | None] = huggingface_hub.get_token
    cached: Callable[[str, str], bool] = _cached
    models_root: Path | None = None
    """Where converted models live; the default user cache folder if None."""
    download: Download = download_files

    def model_ready(self, preset: ModelPreset) -> bool:
        if preset.needs_conversion:
            return (Path(whisper_model_path(preset, root=self.models_root)) / "model.bin").exists()
        return self.has(preset.cache_repo or preset.source, preset.files)

    def has(self, repo: str, files: tuple[str, ...]) -> bool:
        return all(self.cached(repo, name) for name in files)


class ModelOfflineError(UserError):
    pass


SPEAKER_MODEL_NAME = f"The speaker model ({DIARIZATION_REPO})"
_CONNECT = "Connect to the internet and transcribe again; once it is downloaded, it works offline."


def speech_model_name(preset: ModelPreset) -> str:
    return f"The speech model {preset.label}"


@dataclass(frozen=True, slots=True)
class _Wanted:
    name: str
    repo: str
    files: tuple[str, ...]
    stage: str


def _reason(error: LocalEntryNotFoundError) -> str:
    cause = error.__cause__
    if cause is not None:
        return f"{type(cause).__name__}: {cause}"
    return str(error).splitlines()[0]


def _without_the_hub(error: BaseException | None) -> LocalEntryNotFoundError | None:
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, LocalEntryNotFoundError):
            return error
        seen.add(id(error))
        error = error.__cause__
    return None


@contextmanager
def offline_explained(name: str) -> Iterator[None]:
    """Libraries fetch missing parts of a model themselves while loading it."""
    try:
        yield
    except Exception as error:
        missing = _without_the_hub(error)
        if missing is None:
            raise
        msg = (
            f"{name} is not on this computer yet, and Hugging Face cannot be reached to download "
            f"it ({_reason(missing)}). {_CONNECT}"
        )
        raise ModelOfflineError(msg) from error


def _download(hub: HuggingFace, wanted: _Wanted, report: Report) -> None:
    report(wanted.stage, 0.0, 0.0)
    with offline_explained(wanted.name):
        hub.download(
            wanted.repo, wanted.files, lambda fraction: report(wanted.stage, 0.0, fraction)
        )
    if not hub.has(wanted.repo, wanted.files):
        # Offline, the hub hands back the part of the model it has without an error.
        msg = (
            f"{wanted.name} is only partly on this computer, and Hugging Face cannot be reached "
            f"to download the rest. {_CONNECT}"
        )
        raise ModelOfflineError(msg)


def fetch_model(hub: HuggingFace, preset: ModelPreset, report: Report) -> None:
    if not hub.model_ready(preset):
        repo = preset.cache_repo or preset.source
        stage = "Downloading speech model"
        _download(hub, _Wanted(speech_model_name(preset), repo, preset.files, stage), report)


def fetch_speaker_model(hub: HuggingFace, report: Report) -> None:
    if not hub.has(DIARIZATION_REPO, DIARIZATION_FILES):
        wanted = _Wanted(
            SPEAKER_MODEL_NAME,
            DIARIZATION_REPO,
            DIARIZATION_FILES,
            "Downloading speaker model",
        )
        _download(hub, wanted, report)
