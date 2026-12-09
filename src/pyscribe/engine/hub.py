"""What is downloaded from Hugging Face, and access to the gated speaker-separation model.

Light on purpose (no torch): the app asks this before it starts an engine. The token is kept
where Hugging Face's own tools keep it (huggingface_hub's token file), so the engine process
and the `hf` command use it too.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import huggingface_hub
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from pyscribe.domain.transcription import DIARIZATION_REPO, ModelPreset
from pyscribe.engine.models import whisper_model_path

TERMS_URL = f"https://huggingface.co/{DIARIZATION_REPO}"
TOKENS_URL = "https://huggingface.co/settings/tokens"
SIGNUP_URL = "https://huggingface.co/join"
UNAUTHORIZED = 401


HUB_ERRORS: tuple[type[Exception], ...] = (HfHubHTTPError,)
"""What a failed request to the Hugging Face Hub raises, for code that only catches it."""


def http_status(error: Exception) -> int | None:
    """Return the HTTP status of a failed Hub request; None for any other error."""
    return error.response.status_code if isinstance(error, HfHubHTTPError) else None


def stored_token() -> str | None:
    """Return the token Hugging Face's own tools use (`hf auth login`, HF_TOKEN), if any."""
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


@dataclass(frozen=True, slots=True)
class HuggingFace:
    """Hugging Face as PyScribe uses it; tests replace the functions that touch the network."""

    check_access: Callable[[str], Access] = _check_access
    store_token: Callable[[str], None] = _store_token
    token: Callable[[], str | None] = huggingface_hub.get_token
    cached: Callable[[str, str], bool] = _cached
    models_root: Path | None = None
    """Where converted models live; the default user cache folder if None."""

    def model_ready(self, preset: ModelPreset) -> bool:
        if preset.needs_conversion:
            return (Path(whisper_model_path(preset, root=self.models_root)) / "model.bin").exists()
        return self.cached(preset.cache_repo or preset.source, preset.cache_file)
